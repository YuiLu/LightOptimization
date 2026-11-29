"""Export E30's auditable result bundle and verify it without Unity."""

import argparse
import collections
import contextlib
import hashlib
import json
import math
import shutil
import statistics
import zipfile

from blackbox_e28_report import write_csv
from blackbox_e29_report import TARGET_SUFFIX, csv_bytes, decode_target, native_ledger, zip_sources
from blackbox_e30 import BASE, E29, MIX, PLANES, ROOT, VIEW_CASES, E29Evidence, digest, dump, read, rows, sha
from blackbox_e30_analysis import algebraic_equivalence, checkpoint_records, hardware_trials, observation_analysis, optional, paired_trials, render_records
from blackbox_e30_protocol import OFF, SEEDS, plan

AUDITS = {"R-target","R-local-gt","R-gt-hashes","A-fixed","D-fixed","G1-native","G2-render-a","G2-render-b","G2-atlas-a","G2-atlas-b","F-gauge","E-fixed"}
COMPUTED = {"B-equivalence","G1-pixels"}
TABLES = {
    "profiling.csv","view-metrics.csv","gt-replay.csv","gt-replay-hashes.csv","camera-matrices.csv","native-lights.csv","plane-geometry.csv","plane-normal.csv","plane-replay.csv",
    "gpu-parity.csv","gpu-column-errors.csv","spot-gpu-acceptance.csv","spot-jacobian.csv","spot-gram-spectra.csv","observation-normal.csv",
    "observation-weak-scan.csv","observation-cameras.csv","cma-handoff.csv","cma-trials.csv","view-branches.csv","visual-stop.csv","visual-refinement.csv",
    "reference-gauge.csv","response-atlas.csv","response-state.csv","response-columns.csv","response-normal.csv","physical-motion.csv","physical-probes.csv",
}


def collect_gates(output, specs, trials):
    gates = {p.stem:read(p) for p in output.glob("*-gate.json")}
    for f in ("A-fixed-selection","M-star"):
        if (output/(f+".json")).is_file():
            gates[f]=read(output/(f+".json"))
    for name, test in (("D-online","triggered"),("C-independent-cma","positive"),("C-ladder","selected"),("E-online","ready")):
        proof=gates.get(name+"-gate")
        gates[name]={"state":"run" if name in specs else "not_triggered" if proof and not proof[test] else "not_run","proof":proof}
    mstar=gates.get("M-star",{})
    for name in ("A-dynamic","B-damping","B-combined"):
        gates[name]={"state":"not_triggered","proof":mstar.get("distances"),
                     "required":"additional true descent and independent recovery of a difficult state, one mechanism at a time"}
    gates["C-view-branches"]={"state":"run" if "C-oracle" in specs else "not_run"}
    gpu=[r for r in trials if r["stage"]=="G1-timing" and r["device"]=="GPU"]
    fractions={}
    for r in gpu:
        profile=rows(output/"arms"/r["arm"]/"profiling.csv")[0]
        fractions[r["arm"]]=float(profile["gram_gradient_s"])/max(1e-30,float(profile["opt_wall_s"]))
    gates["G1-gram-gpu"]={"state":"not_triggered","proof":fractions,"required":"two high-dimensional repeats at >20% and GPU-resident columns",
                          "resident_columns":False}
    selection=mstar.get("distance")
    independent=[r for r in trials if r["stage"]=="C-independent" and r["distance_m"]==selection and r["physical_pass"]]
    all_fixed={r["case"] for r in trials if r["stage"]=="C-core" and r["case"] in MIX[:2] and r["distance_m"]==selection and r["physical_pass"]}
    fixed={r["case"] for r in independent if "independent-fixed-" in r["case"]}
    colored={r["case"] for r in independent if "independent-color-" in r["case"]}
    control=all(any(r["physical_pass"] for r in trials if r["case"]==name and r["stage"]=="A-online" and r["distance_m"] in (selection,2))
                for name in (PLANES[0],PLANES[2]))
    gates["mixed_mainline"]={"state":"passed" if len(fixed|all_fixed)>=2 and fixed and colored and control else "failed_technical_gate",
                             "independent_fixed":sorted(fixed),"independent_colored":sorted(colored),
                             "original_successes_fixed":sorted(all_fixed),"retained_spot_controls":control}
    return gates


def parity(native, specs, dest):
    original=rows(E29/"gpu-parity.csv")
    historical={a["id"]:a.get("historical") for a in specs.get("G1-native",{}).get("arms",[])}
    def key(r,arm):
        return (arm,r["input"],r["dimension"],r["views"],r["stencil"],r["axis"],r["what"])
    new={key(r,historical[r["arm"]]):r for r in native if historical.get(r["arm"])}
    pairs=[]
    for r in original:
        q=new.get(key(r,r["arm"]))
        pairs.append(dict(historical=r["arm"],native=q["arm"] if q else "",input=r["input"],axis=r["axis"],what=r["what"],stencil=r["stencil"],
                          old_pass=r["pass"],new_pass=q["pass"] if q else "",old_relative=r["relative_l2"],new_relative=q["relative_l2"] if q else ""))
    write_csv(dest/"gpu-historical-reconciliation.csv",pairs)
    pixels=[q for q in optional(dest/"gpu-pixel-replay.csv") if q["backend"]=="stable_gpu_to_fp64"]
    return dict(old_checks=len(original),old_failures=sum(r["pass"]=="0" for r in original),replayed_historical=sum(bool(q["native"]) for q in pairs),
                old_failures_now_passing=sum(q["old_pass"]=="0" and q["new_pass"]=="1" for q in pairs),
                native_checks=len(native),native_failures=sum(r["pass"]=="0" for r in native),
                raw_checks=len(pixels),stable_raw_passes=sum(r["parity_pass"]=="1" for r in pixels))


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def input_roundtrips(arm,case,result):
    changes=[]
    for name in ("initial","truth"):
        frozen=case.get(name)
        if not frozen:
            continue
        received=result[name]
        if len(frozen)!=len(received):
            raise ValueError(f"{arm}: {name} encoded dimension changed")
        for i,(a,b) in enumerate(zip(frozen,received)):
            if a!=b:
                delta=abs(a-b)
                ulp=max(math.ulp(a),math.ulp(b))
                # Snapshots and materialized fixtures have crossed Unity's decimal JSON serializer before.
                from_unity=case.get("e28Fixture")=="independent" or (case.get("pose_evidence") and name=="initial")
                if not (from_unity and delta<=ulp):
                    raise ValueError(f"{arm}: frozen {name}[{i}] changed by {delta:.17g}")
                changes.append(dict(arm=arm,field=name,encoding_index=i,frozen=a,unity_receipt=b,
                                    absolute_difference=delta,one_ulp=ulp))
    return changes


def export(output, dest, evidence, project=None, partial=False):
    if not output.is_dir():
        raise ValueError(f"No experiment at {output}")
    dest.mkdir(parents=True,exist_ok=True)
    project=project or ROOT/"results/e30-work/project"
    specs={s["stage"]:s for s in (read(p) for p in sorted(output.glob("manifest-*.json")))}
    sources={s["source"]:read(output/f'source-{s["source"]}.json') for s in specs.values()}
    records,targets,tables,large={},{},collections.defaultdict(list),{}
    trials,files,errors,roundtrips=[],[],[],[]
    environment={}
    image_sources={"C-core-complex-mix-p1-L0","C-off-complex-mix-p1-Off-L0"}
    for s in specs.values():
        dump(dest/f'manifest-{s["stage"]}.json',s)
        for a in s["arms"]:
            name=a["id"]
            f=output/"arms"/name
            c=s["cases"][a["case"]]
            if not (f/"result.json").is_file():
                errors.append(f"{name}: missing native result")
                continue
            r=read(f/"result.json")
            if name in records:
                errors.append(f"{name}: duplicate native result")
                continue
            numeric_failure=a["stage"]=="G1-native" and r.get("stop") in ("fixed_gpu_parity","spot_api_and_jacobian") and r["status"]=="failed"
            if r["status"]!="completed" and not numeric_failure:
                errors.append(f'{name}: {r["status"]} {r.get("reason","")}')
                continue
            key=c["e28Target"]
            targets[key]=read(output/"targets"/(key+".json"))
            if r["targetSha256"]!=targets[key]["hash"] or r["sourceSha256"]!=s["code"]:
                errors.append(f"{name}: changed target or build")
            try:
                fixture=output/"targets"/"fixtures"/a["case"]/"fixture.json"
                entry=read(fixture) if c.get("e28Fixture") and fixture.is_file() else c
                roundtrips.extend(input_roundtrips(name,entry,r))
            except ValueError as ex:
                errors.append(str(ex))
            errors.extend(native_ledger(name,a["cap"],r,optional(f/"query-log.csv"),optional(f/"profiling.csv")))
            line=hardware_trials(a,c,r,f,a["stage"] in AUDITS)
            if a["stage"]=="F-reference" and a.get("label") in ("fixed_power","nominal_color"):
                line.update(status="superseded_gauge_layout",reason="The r3 Point layout did not apply the per-light pin.")
            if a["stage"] in ("C-oracle","D-branch-snapshot","F-visual") and (origin:=c.get("pose_evidence")):
                previous=output/"arms"/origin/"result.json"
                history=read(previous) if previous.is_file() else evidence.result(origin)
                line["historical_fit_images"]=history["cameras"]
                line["fit_images_with_snapshot_history"]=history["cameras"]+r["cameras"]
            if numeric_failure:
                line["status"]="completed_audit_failing_tolerance"
            trials.append(line)
            if c["scene"] not in environment:
                scene=read(f/"scene.json")
                device=rows(f/"target.csv")[0]
                environment[c["scene"]]={k:scene[k] for k in ("unity","urp","renderer","gpu","graphics","colorSpace")}
                environment[c["scene"]].update(driver=device["driver"],scene_sha256=c["scene_sha256_actual"])
            members={}
            for path in sorted(f.iterdir()):
                if path.suffix in (".csv",".json",".state") or path.name=="render-replay.rgb" or (
                    name in image_sources and path.name in ("gt-v3.png","final-v3.png")):
                    member=f"arms/{name}/{path.name}"
                    files.append((member,path))
                    members[path.name]={"member":member,"sha256":sha(path)}
                    if path.name in TABLES:
                        data=rows(path)
                        if a.get("e30FitViews")==3 and path.name=="view-metrics.csv":
                            for row in data:
                                if row.get("view") in ("3","4") and row.get("role")=="train_retake":
                                    row["role"]="auxiliary_retake"
                        if c.get("e28Transform")=="display" and path.name=="view-metrics.csv":
                            for row in data:
                                row.update(raw_nrmse="",log_nrmse="")
                        tables[path.name].extend(data)
                elif path.name in ("response-probes-v1.gz","response-probes-v1.bin"):
                    large[name]={"relative":path.relative_to(output).as_posix(),"sha256":sha(path),"bytes":path.stat().st_size}
            records[name]={"case":a["case"],"stage":a["stage"],"source":s["source"],"target":key,"members":members}
    for tag in sorted((set(plan()["mandatory"])|set(plan()["separate_required_core"]))-set(specs)-COMPUTED):
        errors.append(f"{tag}: mandatory stage missing")
    for fname in ("gpu-pixel-replay.csv","cpu-trust-replay.log"):
        if (output/fname).is_file():
            shutil.copyfile(output/fname,dest/fname)
        else:
            errors.append(f"{fname}: compute replay missing")
    basis={}
    if "A-fixed" in specs and not any("A-fixed-" in q for q in errors):
        basis=algebraic_equivalence(output,dest)
        if basis["passes"]!=basis["checks"]:
            errors.append("B-equivalence: transport tolerance exceeded")
    if "D-fixed" in specs and not any("D-fixed-" in q for q in errors):
        observation_analysis(output,dest)
    gate=collect_gates(output,specs,trials)
    for tag in ("D-online","C-independent-cma","C-ladder","E-online"):
        if gate[tag]["state"]=="not_run":
            errors.append(f"{tag}: conditional gate or triggered run missing")
    if errors and not partial:
        dump(output/"export-errors.json",errors)
        raise ValueError(f"{len(errors)} validation errors. See {output/'export-errors.json'}. {errors[:8]}")
    for name,data in tables.items():
        write_csv(dest/name,data)
    write_csv(dest/"trials.csv",trials)
    write_csv(dest/"input-roundtrip.csv",roundtrips)
    write_csv(dest/"paired-trials.csv",paired_trials(trials))
    repeatability(dest,trials)
    write_timing(dest,trials,tables["profiling.csv"])
    native=[q for q in tables["gpu-parity.csv"] if records[q["arm"]]["stage"]=="G1-native"]
    proof=parity(native,specs,dest)
    cp=[]
    if "G2-state" in specs and not any("G2-state-" in q for q in errors):
        cp=checkpoint_records(output,specs["G2-state"])
        write_csv(dest/"checkpoint-replay.csv",cp)
    render=[]
    if {"G2-render-a","G2-render-b"}.issubset(specs) and not any("G2-render-" in q for q in errors):
        prefix="G2-atlas" if {"G2-atlas-a","G2-atlas-b"}.issubset(specs) and not any("G2-atlas-" in q for q in errors) else "G2-render"
        render=render_records(output,specs[prefix+"-a"],prefix)
        write_csv(dest/"render-process-comparison.csv",render)
    dump(dest/"gates.json",gate)
    dump(dest/"render-environment.json",environment)
    write_status(dest,gate,trials)
    for f in output.glob("*.json"):
        if f.name.startswith(("protocol","execution-","independent-fixtures","parity-archive","M-star","A-fixed-selection","F-visual-snapshot")):
            shutil.copyfile(f,dest/f.name)
    if (output/"unity-G1-pixels-r1-compile.log").is_file():
        text=(output/"unity-G1-pixels-r1-compile.log").read_text(encoding="utf-8",errors="replace")
        excerpt=dict.fromkeys(line for line in text.splitlines() if "error CS" in line or "return code 1" in line)
        (dest/"rejected-r1-compile.log").write_text("\n".join(excerpt)+"\n",encoding="utf-8")
        for name,alias in (("source-r1.json","rejected-source-r1.json"),("native-source-r1.zip","rejected-native-source-r1.zip")):
            shutil.copyfile(output/name,dest/alias)
    assets={}
    for rev,s in sources.items():
        for f in (output/f"source-{rev}.json",output/f"native-source-{rev}.zip"):
            shutil.copyfile(f,dest/f.name)
        for name,value in s["source"].items():
            if name.startswith("Assets/LightingMvp/"):
                continue
            p=next((q for q in (project/name, output/"baseline-assets"/name, ROOT/"Light"/name) if q.is_file() and sha(q)==value), None)
            if p is None:
                errors.append(f"{rev}: missing exact asset {name}")
                continue
            assets[value]=(f"assets/{value}/{name}",p)
    paths=[]
    for key in targets:
        if key not in evidence.targets:
            paths.extend((f"targets/{key}{ext}",output/"targets"/(key+ext)) for ext in (".json",".rgb"))
    for p in (output/"observations").glob("*"):
        if p.is_file():
            paths.append((p.relative_to(output).as_posix(),p))
    paths.extend((p.relative_to(output).as_posix(),p) for p in (output/"targets"/"fixtures").glob("*/*") if p.is_file())
    index=dict(baseline=BASE,records=records,targets=targets,asset_members={k:v[0] for k,v in assets.items()},raw_hdr_local=large,
               e29_target_index_sha256=sha(E29/"frozen-render-inputs-index.json"),
               native=zip_sources(dest,"native-ledger",files),
               assets=zip_sources(dest,"unity-assets",list(assets.values())),
               inputs=zip_sources(dest,"native-inputs",paths,encode_targets=True),
               superseded=archive_superseded(output,dest))
    dump(dest/"evidence-index.json",index)
    totals=dict(count=len(trials),stages={tag:len(s["arms"]) for tag,s in specs.items()},gates=gate,b_equivalence=basis,gpu_parity=proof,
                snapshot_encoding_roundtrips={"changed_scalars":len(roundtrips),"maximum_absolute":max(
                    (r["absolute_difference"] for r in roundtrips),default=0)},
                checkpoint={"checks":len(cp),"exact":sum(r["convergence"]=="exact" for r in cp),
                            "approximate":sum(r["convergence"]=="approximate" for r in cp)},
                render={"checks":len(render),"bitwise":sum(r["bitwise"] for r in render)},export_errors=errors)
    dump(dest/"stage-summary.json",totals)
    write_readme(dest,trials,totals)
    if not partial:
        verify(dest,evidence)


def write_status(dest,gates,trials):
    out=[dict(kind="native",stage=r["stage"],id=r["arm"],status=("completed_pass" if r["physical_pass"] else "completed_fail")
              if r["status"]=="completed" else r["status"],receipt=r["arm"]) for r in trials]
    distance=gates.get("M-star",{}).get("distance",0)
    for case in MIX:
        for mode,d in (("C0",0),("C1",2),("C2-Mstar",distance)):
            out.append(dict(kind="alias",stage="C-core",id=f"{case}-{mode}",status="reused_same_method",receipt=f"C-core-{case}-L{d:g}"))
        for seed in SEEDS:
            out.append(dict(kind="alias",stage="C-cma",id=f"{case}-CMA-Mstar-s{seed}",status="reused_same_method",
                            receipt=f"C-cma-{case}-L{distance:g}-s{seed}"))
    for row in trials:
        if row["stage"]=="C-independent" and row["distance_m"]==distance:
            out.append(dict(kind="alias",stage=row["stage"],id=f'{row["case"]}-Mstar',status="reused_same_method",receipt=row["arm"]))
    for case in OFF:
        name=case+"-Off"
        out.append(dict(kind="alias",stage="C-off",id=f"{name}-Mstar",status="reused_same_method",receipt=f"C-off-{name}-L{distance:g}"))
    for tag in plan()["conditional"]:
        out.append(dict(kind="gate",stage=tag,id=tag,status=gates[tag]["state"]))
    write_csv(dest/"manifest-status.csv",out)


def archive_superseded(output,dest):
    prior=output/"superseded"
    data=[]
    payload=[]
    for manifest in sorted(prior.glob("*/manifest-*.json")):
        root=manifest.parent
        spec=read(manifest)
        payload.append((manifest.relative_to(output).as_posix(),manifest))
        for a in spec["arms"]:
            folder=root/"arms"/a["id"]
            r=read(folder/"result.json")
            data.append(dict(arm=a["id"],stage=spec["stage"],revision=spec["source"],
                             original_status=r["status"],reason=r["reason"],native_images=r["cameras"],
                             receipt=f'{folder.relative_to(output).as_posix()}/result.json'))
            for p in sorted(folder.iterdir()):
                if p.suffix in (".json",".csv"):
                    payload.append((p.relative_to(output).as_posix(),p))
    write_csv(dest/"superseded-status.csv",data)
    return zip_sources(dest,"superseded-native",payload)


def write_timing(dest,trials,profiles):
    lookup={r["arm"]:r for r in profiles}
    groups=collections.defaultdict(list)
    for r in trials:
        if r["stage"]=="G1-timing":
            groups[r["case"],r["device"]].append(r)
    table=[]
    for (case,device),samples in sorted(groups.items()):
        def med(k):
            return statistics.median(float(s[k]) for s in samples)
        def exclusive(k):
            return statistics.median(float(lookup[s["arm"]][k]) for s in samples)
        table.append(dict(case=case,device=device,repetitions=len(samples),passes=sum(s["physical_pass"] for s in samples),
                          median_fit_images=med("fit_images"),median_optimization_s=med("solve_seconds"),
                          median_terminal_f=med("final_f"),median_models=med("models"),
                          median_gram_s=exclusive("gram_gradient_s"),median_native_render_s=exclusive("render_s")))
    write_csv(dest/"gpu-timing-summary.csv",table)


def repeatability(dest,trials):
    identical={(r["case"],r["distance_m"]):r for r in trials if r["stage"]=="A-online"}
    replica=[]
    for r in trials:
        if r["stage"]!="C-core":
            continue
        q=identical.get((r["case"],r["distance_m"]))
        if q and all(r[k]==q[k] for k in ("source_sha256","target_sha256","cap","fit_views")):
            replica.append(dict(first=q["arm"],retake=r["arm"],independent_gt=False,same_pass=r["physical_pass"]==q["physical_pass"],
                delta_f=r["final_f"]-q["final_f"],delta_fit_images=r["fit_images"]-q["fit_images"],
                delta_max_position_cm=r["final_max_position_cm"]-q["final_max_position_cm"]))
    write_csv(dest/"a-c-same-input-replicas.csv",replica)


def verify(dest, evidence):
    index=read(dest/"evidence-index.json")
    summary=read(dest/"stage-summary.json")
    specs={s["stage"]:s for s in (read(p) for p in sorted(dest.glob("manifest-*.json")))}
    expected={a["id"]:(a,s) for s in specs.values() for a in s["arms"]}
    errors=list(summary["export_errors"])
    if sum(len(s["arms"]) for s in specs.values())!=len(expected):
        errors.append("Duplicate arm IDs in manifests")
    if set(expected)!=set(index["records"]):
        errors.append("Native archive coverage differs from the manifest")
    if index["baseline"]!=BASE or index["e29_target_index_sha256"]!=sha(E29/"frozen-render-inputs-index.json"):
        errors.append("Upstream evidence has changed")
    if (set(plan()["mandatory"]) | set(plan()["separate_required_core"]))-set(specs)-COMPUTED:
        errors.append("Mandatory stage missing")
    if summary["stages"]!={k:len(v["arms"]) for k,v in specs.items()}:
        errors.append("Stage counts differ from manifests")
    gates=read(dest/"gates.json")
    distance=gates["M-star"]["distance"]
    alternate=int(distance!=0)
    fixed_choices=len({0,2,distance})
    counts={"R-target":10,"R":15,"R-local-gt":10,"R-gt-hashes":20,"A-fixed":75,"A-online":12,"C-core":4*fixed_choices,
            "C-cma":4*3*(1+alternate),"C-long":1+alternate,"C-off":4*fixed_choices,"C-oracle-base":27+4*alternate,
            "C-independent":4*(1+alternate),"D-fixed":16,"G1-native":19,"G1-timing":34,"G2-state":18,
            "G2-render-a":6,"G2-render-b":6,"G2-atlas-a":6,"G2-atlas-b":6,"E-fixed":12,"F-visual":15,"F-reference":35,"F-calibration-gauge":8,"F-gauge":3}
    if gates["D-online"]["state"]=="run":
        counts["D-online"]=len(VIEW_CASES)*4*(1+alternate)
    if gates["C-ladder"]["state"]=="run":
        counts["C-ladder"]=3
    if gates["C-independent-cma"]["state"]=="run":
        counts["C-independent-cma"]=4*3
    for name,count in counts.items():
        if len(specs.get(name,{}).get("arms",[]))!=count:
            errors.append(f"{name}: preregistered arm count {count} not met")
    report=rows(dest/"trials.csv")
    lookup={r["arm"]:r for r in report}
    if len(report)!=len(lookup) or set(lookup)!=set(expected):
        errors.append("Trial table has missing or duplicate receipts")

    with contextlib.ExitStack() as stack:
        members={}
        for kind in ("native","inputs","assets","superseded"):
            for name,ref in index[kind].items():
                path=dest/name
                if not path.is_file():
                    errors.append(f"Missing {name}")
                    continue
                if sha(path)!=ref["sha256"]:
                    errors.append(f"Archive hash mismatch {name}")
                packet=stack.enter_context(zipfile.ZipFile(path))
                if packet.namelist()!=ref["members"]:
                    errors.append(f"Archive member set changed {name}")
                for tag in packet.namelist():
                    if tag in members:
                        errors.append(f"Duplicate archived member {tag}")
                    members[tag]=packet

        def take(tag):
            return members[tag].read(tag)

        superseded=rows(dest/"superseded-status.csv")
        timing_attempts=[r for r in superseded if r["stage"]=="G1-timing"]
        if not any(r["original_status"]=="failed" for r in timing_attempts) or len(timing_attempts)!=34:
            errors.append("Missing superseded G1 timing evidence")
        for old in superseded:
            r=json.loads(take(old["receipt"]))
            if old["arm"]!=r["id"] or old["original_status"]!=r["status"]:
                errors.append(f'{old["arm"]}: superseded receipt disagrees with the index')

        for key,ref in index["targets"].items():
            if key in evidence.targets:
                if evidence.targets[key]!=ref:
                    errors.append(f"Inherited E29 target changed {key}")
                continue
            path=f"targets/{key}"
            if path+".json" not in members or path+TARGET_SUFFIX not in members:
                errors.append(f"Missing target {key}")
                continue
            if digest(json.loads(take(path+".json")))!=digest(ref):
                errors.append(f"Target receipt changed {key}")
            rgb=decode_target(take(path+TARGET_SUFFIX))
            train=448*256*3*3*4
            if sha_bytes(rgb)!=ref["framesSha256"] or sha_bytes(rgb[:train])!=ref["hash"]:
                errors.append(f"Frozen HDR checksum changed {key}")
        for name in [k for k in members if k.startswith("observations/") and k.endswith(TARGET_SUFFIX)]:
            checksum=name.removesuffix(TARGET_SUFFIX)+".sha256"
            if checksum not in members or sha_bytes(decode_target(take(name)))!=take(checksum).decode().strip():
                errors.append(f"Additional camera HDR checksum changed {name}")
        for p in sorted(dest.glob("source-*.json")):
            source=read(p)
            code={k:v for k,v in source["source"].items() if k.startswith("Assets/LightingMvp/") and not k.endswith(".meta")}
            with zipfile.ZipFile(dest/f'native-source-{source["revision"]}.zip') as z:
                if {name:sha_bytes(z.read(name)) for name in z.namelist()}!=code or digest(code)!=source["code"]:
                    errors.append(f'{source["revision"]}: executable hash mismatch')
            for key,hash0 in source["source"].items():
                if not key.startswith("Assets/LightingMvp/") and index["asset_members"].get(hash0) not in members:
                    errors.append(f'{source["revision"]}: missing archived asset {key}')
        for hash0,key in index["asset_members"].items():
            if key in members and sha_bytes(take(key))!=hash0:
                errors.append(f"Asset content changed {key}")

        roundtrips=[]
        for name,row in index["records"].items():
            if name not in expected or name not in lookup:
                continue
            a,s=expected[name]
            rfiles={}
            for key,ref in row["members"].items():
                if ref["member"] not in members:
                    errors.append(f'{name}: missing {key}')
                    continue
                b=take(ref["member"])
                if sha_bytes(b)!=ref["sha256"]:
                    errors.append(f'{name}: {key} checksum mismatch')
                if key in ("result.json","query-log.csv","profiling.csv"):
                    rfiles[key]=b
            if not all(k in rfiles for k in ("result.json","query-log.csv","profiling.csv")):
                errors.append(f"{name}: essential native receipt missing")
                continue
            r=json.loads(rfiles["result.json"])
            case=s["cases"][a["case"]]
            try:
                fixture=f"targets/fixtures/{a['case']}/fixture.json"
                entry=json.loads(take(fixture)) if case.get("e28Fixture") and fixture in members else case
                roundtrips.extend(input_roundtrips(name,entry,r))
            except ValueError as ex:
                errors.append(str(ex))
            journal=csv_bytes(rfiles["query-log.csv"])
            errors.extend(native_ledger(name,a["cap"],r,journal,csv_bytes(rfiles["profiling.csv"])))
            line=lookup[name]
            if (r["id"]!=name or r["sourceSha256"]!=s["code"] or r["targetSha256"]!=index["targets"][row["target"]]["hash"] or
                int(line["fit_images"])!=r["cameras"] or line["physical_pass"]!=str(r["pass"]) or
                int(line["first_incumbent_image"])!=r["firstIncumbentCamera"] or line["target_sha256"]!=r["targetSha256"]):
                errors.append(f"{name}: native receipt disagrees with manifest and CSV")
            if a["stage"]=="C-cma":
                handoff=row["members"].get("cma-handoff.csv")
                data=csv_bytes(take(handoff["member"])) if handoff else []
                if len(data)!=1 or int(data[0]["cma_allocated"])!=1890 or int(data[0]["cma_cameras"])>1890:
                    errors.append(f"{name}: invalid CMA handoff allocation")
            if a["stage"]=="F-calibration-gauge":
                pinned=[3] if a["label"]=="fixed_power" else [28,29] if case["mode"]=="colored" else [28]
                layout=csv_bytes(take(row["members"]["layout-audit.csv"]["member"]))
                all_poses=[r["final"],*[list(map(float,q["theta"].split(";"))) for q in journal if q["theta"]]]
                if any(int(l["encoding_index"]) in pinned for l in layout) or not all(
                    all(abs(x[j]-r["initial"][j])<=1e-14 for j in pinned) for x in all_poses):
                    errors.append(f"{name}: nominal gauge was not fixed throughout optimization")
        if len(roundtrips)!=len(rows(dest/"input-roundtrip.csv")) or any(
            r["absolute_difference"]>r["one_ulp"] for r in roundtrips):
            errors.append("Snapshot decimal representation audit differs")
    if summary["count"]!=len(expected):
        errors.append("Main result count differs from native arm count")
    paired=rows(dest/"paired-trials.csv")
    for q in paired:
        left,right=lookup[q["control"]],lookup[q["variant"]]
        if left["target_sha256"]!=right["target_sha256"] or left["cap"]!=right["cap"]:
            errors.append(f'{q["variant"]}: invalid matched pair')
    g=summary["gpu_parity"]
    if g["old_checks"]!=942 or g["old_failures"]!=8 or g["replayed_historical"]!=942 or g["raw_checks"]!=50:
        errors.append(f"Incomplete numeric parity coverage {g}")
    if summary["b_equivalence"].get("checks")!=60 or summary["b_equivalence"].get("passes")!=60:
        errors.append("Incomplete covariance evidence")
    if summary["checkpoint"]["checks"]!=12 or summary["render"]["checks"]!=90:
        errors.append("Incomplete serialisation or fixed-scene replay")
    for tag in plan()["conditional"]:
        if gates[tag]["state"]=="not_run":
            errors.append(f"Unresolved conditional stage {tag}")
    if any(r["kind"]=="alias" and r["receipt"] not in lookup for r in rows(dest/"manifest-status.csv")):
        errors.append("Unresolved method alias")
    if (dest/"figures/index.json").is_file():
        for name,f in read(dest/"figures/index.json").items():
            if sha(dest/"figures"/name)!=f["sha256"]:
                errors.append(f"Generated figure changed {name}")
    if errors:
        raise ValueError(f"{len(errors)} evidence errors. {errors[:12]}")
    print(f"E30 verified {len(expected)} native arms, {len(index['targets'])} immutable targets, and {len(paired)} matched comparisons.")


def write_readme(dest,trials,summary):
    stages=summary["stages"]
    g=summary["gpu_parity"]
    b=summary["b_equivalence"]
    d=summary["gates"]
    def passes(stage):
        values=[r for r in trials if r["stage"]==stage and r["status"]=="completed"]
        return f"{sum(bool(r['physical_pass']) for r in values)}/{len(values)}"
    distance=d.get("M-star",{}).get("distance",0)
    opt="球面 C3-A" if distance==0 else f"固定 {distance:g} m 平面 C3-A"
    state="达到门槛" if d["mixed_mainline"]["state"]=="passed" else "未达到推广门槛"
    lines=[
        "# E30 Unity 原生灯光黑盒优化",
        "",
        f"共收到 {len(trials)} 份原生回执。E29 基线重跑 {passes('R')}。M* 冻结为{opt}，七灯方案{state}。",
        "",
        "本轮沿用 Unity 2022.3.62f3c1、URP Forward+、匹配原生 HDR、Signed Log 和跨灯完整稠密 LM。"
        "研究运行按真实 Hard 目标接受候选。Shadow Off 组单独冻结同物理 GT 的目标、相机和尺度。"
        "拟合、复验、审计和目标拍摄按实际原生相机图分别记账。",
        "",
        "测试使用隔离项目。E29 无损输入先逐文件校验，用于历史 GT 复拍和冻结像素回放。"
        "本机资产存在哈希差异，匹配回归和后续试次重新建立目标身份。Room 通过仓库已有构建入口恢复。"
        "执行资产、源码和匹配目标均已归档。",
        "",
        "历史 Classroom 回归使用 Christophe Seux 的 Classroom 样例，许可为 CC0。"
        "[Blender 官方样例页](https://www.blender.org/download/demo-files/#classroom)",
        "",
        "## 结果",
        "",
        f"- A 组完成 {stages.get('A-fixed',0)} 个固定模型和 {stages.get('A-online',0)} 个恢复臂。"
        f"参与在线对照的非 2 m 固定距离由固定扫描选定为 {d.get('A-fixed-selection',{}).get('distance','缺失')} m。",
        f"- B 组完成 {b.get('passes',0)}/{b.get('checks',0)} 次 FP64 阻尼协变验证。"
        f"实际步最大相对误差为 {b.get('maximum_relative_step_error',0):.3g}。动态距离和新阻尼按冻结门槛登记。",
        f"- C 组七灯 Hard {passes('C-core')}，CMA→LM {passes('C-cma')}，匹配 Off {passes('C-off')}，"
        f"独立 GT {passes('C-independent')}。同法别名保存在试次台账。",
        f"- D 组完成 {stages.get('D-fixed',0)} 个五视角固定模型，D2 状态为 {d['D-online']['state']}。"
        "独立评估相机编号为 5、6，分辨率为 896×512。",
        f"- G1 冻结像素 GPU 稳定差分对照通过 {g['stable_raw_passes']}/{g['raw_checks']}，"
        f"原口径重验覆盖 {g['replayed_historical']}/{g['old_checks']}，原失败转为通过 {g['old_failures_now_passing']}/{g['old_failures']}。"
        f"原生 {g['native_checks']} 项中有 {g['native_failures']} 项未达原容差。",
        f"- G2 有 {summary['checkpoint']['checks']} 组断点配对，精确 {summary['checkpoint']['exact']}，"
        f"近似 {summary['checkpoint']['approximate']}。固定灯阵复拍有 {summary['render']['bitwise']}/{summary['render']['checks']} 份逐位一致。",
        f"- E1 有 {stages.get('E-fixed',0)} 组配对，E2 状态为 {d['E-online']['state']}。"
        f"F1 有 {stages.get('F-visual',0)} 个应用停止臂。F2 的 35 个有效臂包含 8 个经逐灯固定轴复验的规范对照，"
        "对应旧回执标为 superseded_gauge_layout。",
        "",
        "## 复核",
        "",
        "- protocol-r1.json、manifest-*.json 与 gates.json 保存预算、样本、执行状态和条件判据。"
        "trials.csv、paired-trials.csv 和 view-metrics.csv 分列物理与图像结果。",
        "- evidence-index.json 索引原生回执、查询日志、执行源码、场景资产和无损目标。E29 目标由仓库的 E29 冻结索引提供。",
        "- input-roundtrip.csv 单列已有快照和独立样本经 Unity 十进制序列化后的一个双精度 ULP 差异。初值、目标像素和源码各有原始回执与哈希。",
        "- figures 收录原生留出图及显示域残差、固定平面恢复、多视角弱方向实测扫描和隔离性能对照。",
        "- raw_hdr_local 是 E1 逐探针浮点原图的本机索引。路径相对 results/e30，包含原图 SHA-256 和复拍清单。"
        "远端收录 E1 原生回执、法方程、逐列误差和原图复拍配方。",
        "- 从仓库根目录运行 python mvp/blackbox_e30_report.py verify，复核归档、配对、计数和哈希。"
        "建议使用 Python 3.12 与 NumPy。批处理入口为 mvp/blackbox_e30.py。",
        "",
    ]
    timing=optional(dest/"gpu-timing-summary.csv")
    if timing:
        med={(r["case"],r["device"]):float(r["median_optimization_s"]) for r in timing}
        gains=[100*(1-med[c,"GPU"]/v) for (c,dev),v in med.items() if dev=="CPU" and (c,"GPU") in med]
        if gains:
            lines.insert(lines.index("## 复核")-1,f"六组隔离计时中，GPU 优化墙钟中位数缩短 {min(gains):.1f}%–{max(gains):.1f}%。各组物理通过数见 gpu-timing-summary.csv。")
    receipts={r["arm"]:r for r in trials}
    def positions(names):
        found=[receipts[n]["final_max_position_cm"] for n in names if n in receipts]
        return found if len(found)==len(names) else []
    findings=[]
    if p:=positions(("A-online-complex-mix-C-p2-L0","A-online-complex-mix-C-p2-L0.5")):
        findings.append(f"同一彩色七灯起点的 0.5 m 平面将最大位置误差从 {p[0]:.1f} cm 降到 {p[1]:.1f} cm，同时失去了单 Spot 和双 Spot 的成功控制。")
    if p:=positions(("D-online-complex-double-C-p2-L0-three","D-online-complex-double-C-p2-L0-five")):
        findings.append(f"原三视角的双 Spot 对照通过，最大位置误差 {p[0]:.2f} cm。等预算五视角组为 {p[1]:.1f} cm，未通过。"
                        "弱方向响应增大只说明观测差异变得更明显。")
    if compact:=receipts.get("F-visual-failure-snapshot-color-mix-visual"):
        findings.append(f"彩色混合的视觉停止诊断在 {compact['fit_images']} 张训练图时停下，"
                        f"最大位置误差为 {compact['final_max_position_cm']:.1f} cm。应用停止与物理准确率分列。")
        if resumed:=receipts.get("F-visual-failure-snapshot-color-mix-research"):
            findings.append(f"同一快照的研究模式续跑将最大位置误差降至 {resumed['final_max_position_cm']:.2f} cm。"
                            f"快照此前耗费 {resumed['historical_fit_images']} 张优化图，研究续跑另用 {resumed['fit_images']} 张。")
    exposed="F-reference-complex-GT-P28-ev+0.5-"
    unc,cal=receipts.get(exposed+"uncalibrated-uncalibrated"),receipts.get(exposed+"known-known")
    if unc and cal:
        findings.append(f"28D Point 的 +0.5 EV 对照中，未标定组的最大有效强度误差为 {unc['final_max_intensity_relative']:.2%}。"
                        f"采用已知标定后为 {cal['final_max_intensity_relative']:.2%}。固定名义强度的组另列，绑定值来自冻结的起点。")
    if findings:
        at=lines.index("## 复核")
        lines[at:at]=["## 配对观察","",*["- "+p for p in findings],""]
    if state_checks:=d.get("E-online-gate",{}).get("state_checks"):
        controls=[r for k,r in state_checks.items() if k.endswith("-single-light")]
        state=d["E-online"]["state"]
        at=lines.index("## 复核")
        lines[at:at]=[f"E1 的 {sum(bool(r['eligible']) for r in controls)}/{len(controls)} 个受控单灯变化满足至少一种重映射方案的筛选条件。"
                      f"真实轨迹多数状态达到门槛的样本数为 {len(d['E-online-gate']['samples'])}。E2 状态为 {state}。",""]
    if summary["export_errors"]:
        lines.insert(2,"此包保留已完成证据。stage-summary.json 记录仍未满足的验收项。")
    (dest/"README.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    from pathlib import Path

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("export","verify"))
    p.add_argument("--output",type=Path,default=ROOT/"results/e30")
    p.add_argument("--dest",type=Path,default=ROOT/"docs/blackbox-e30")
    p.add_argument("--project",type=Path,default=ROOT/"results/e30-work/project")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    evidence=E29Evidence()
    if args.command=="verify":
        verify(args.dest,evidence)
    else:
        export(args.output,args.dest,evidence,args.project,partial=args.partial)


if __name__=="__main__":
    main()
