"""Validate E36-C results and write the analysis, native receipts and L0 replay bundles."""

from collections import Counter, defaultdict
import json
import zipfile

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import rig_hash
from blackbox_e32c_report import write_csv
from blackbox_e33c_report import write_json, zip_files
from blackbox_e34c_experiments import write_jsonl
import blackbox_e36c_archive as archive
import blackbox_e36c_eval as evaluator
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_sparse as sparse
import blackbox_e36c_trials as trials
import blackbox_e36c_views as cviews

SCHEMA="lightoptimization.e36c.v1"
PHASE_SCHEDULES=("A-near-support","B-development","B-independent-and-controls","C-view-factorial","C-exact-and-near","C-Bstar","D-fixed-dual-start")
BLOCK_R="The Inside Stage seed3433 repeat gate exceeded the registered 1e-10 objective-difference threshold in both panels."


def semis(xs):
    return ";".join(str(x) for x in xs)


def analysis_tables(args,frozen,hard):
    sparse_rows,trace,atom,margins,observability,synthetic=[],[],[],[],[],{}
    hard_lookup={(r["pool"],r["method"]):r for r in hard}
    noise_rows=e32.table(args.report/"dictionary-repeat.csv")
    margin_noise={}
    for r in noise_rows:
        if r["accepted_post_warm"]!="1":
            continue
        case=frozen["pools"][r["pool"]]["case"]
        prior=margin_noise.setdefault(case,dict(raw=0.0,log=0.0,pools=set()))
        prior["raw"]=max(prior["raw"],float(r["raw_F_delta"]))
        prior["log"]=max(prior["log"],float(r["log_F_delta"]))
        prior["pools"].add(r["pool"])
    timing=args.work/"B-verified-gradient-timing.json"
    timing=e32.load(timing) if timing.is_file() else {}
    for path in sorted((args.work/"analysis").glob("*-1v.json")):
        key=path.name.removesuffix("-1v.json")
        item=e32.load(path)
        core=key in plan.A_POOLS+plan.ORACLE_POOLS
        for mode in ("real","synthetic"):
            if mode not in item:
                continue
            for method,sol in item[mode].items():
                r=dict(pool=key,case=item["case"],seed=item["seed"],oracle=item["oracle"],target_kind=mode,method=method,
                       evaluation_scope="P0 core" if core else "locked input outside offline method selection",
                       fit_seconds=sol["seconds"],stop=sol["stop"],complete_K=int(sol["complete"]),fit_count=sol["fits"],
                       modeled_candidate_seconds=sol["standalone_candidate_s"],column_images_logical=item["olat_images"],
                       gram_and_weights_seconds=item["prepare_s"],dictionary_capture_seconds=item["acquisition_s"])
                if sol["complete"]:
                    r.update(support_ids=semis(sol["ids"]),intensity=semis(sol["powers"]),lower_slots=semis(sol["low"]),
                             upper_slots=semis(sol["high"]),raw_proxy=sol["raw"],log_proxy=sol["log"],
                             nnls_KKT=sol["kkt"],nnls_converged=int(sol["converged"]),match_60=sol["support_match_60"],
                             exact_support_count=sol["support_exact_count"],bottleneck_cm=sol["support_bottleneck_cm"])
                native_score=hard_lookup.get((key,method),{}) if mode=="real" else {}
                r.update({k:v for k,v in native_score.items() if k.startswith(("hard_", "score_offline_"))})
                sparse_rows.append(r)
                profiled=timing.get(f"{key}/{mode}/{method}",{})
                for i,step in enumerate(sol["trace"]):
                    x=dict(step)
                    if profiled.get("verified"):
                        x.update(profiled["trace"][i],gradient_timing_source="same-column same-step trace replay")
                    trace.append(dict(pool=key,case=item["case"],target_kind=mode,method=method,**x))
                atom.extend(dict(pool=key,case=item["case"],target_kind=mode,**x) for x in sol.get("atom_rank",[]))
        if "observations" in item:
            summary=item["observations"]
            observability.append(dict(pool=key,case=item["case"],seed=item["seed"],oracle=item["oracle"],
                support=semis(item["nearest_support"]["ids"]),nearest_cm=semis(item["nearest_support"]["errors_cm"]),
                norm_p0_p50_p90_max=semis(np.percentile(summary["column_norms"],[0,50,90,100]).tolist()),
                raw_support_sigma=semis(summary["raw_support"]["singular_values"]),normalized_support_sigma=semis(summary["normalized_support"]["singular_values"]),
                raw_gram_min_eigen=summary["minimum_raw_gram_eigen"],normalized_gram_min_eigen=summary["minimum_normalized_gram_eigen"],
                rejected_columns=semis(summary["rejected_cols"]),coherence_p50_p90_p99_max=semis(summary["coherence_abs_p50_p90_p99_max"]),
                support_column_norms=semis(summary["support_norms"]),partial_column_residual_norm=semis(summary["projected_remaining_norms"]),
                paired_true_to_near_angle_degree=semis(summary["real_to_near_column_angle_deg"]),
                nearest_wrong_correlations=json.dumps(summary["max_wrong_cross_coherence"],separators=(",",":")),
                **{k:v for k,v in item["numeric"].items() if k!="views"}))
            hard_probe=[r for r in hard if r["pool"]==key and r["method"] in ("B0","near-support","swap-1","swap-2")]
            for row in item["margins"]:
                noise=margin_noise.get(item["case"])
                ratios={}
                if noise is not None and row["target_kind"]=="real":
                    ratios=dict(noise_pools=semis(sorted(noise["pools"])),raw_F_noise=noise["raw"],log_F_noise=noise["log"],
                                raw_margin_to_noise=abs(row["raw_margin"])/max(noise["raw"],1e-15),
                                log_margin_to_noise=abs(row["log_margin"])/max(noise["log"],1e-15))
                margins.append(dict(pool=key,case=item["case"],seed=item["seed"],
                    native_Hard_scores=json.dumps({r["method"]:r.get("hard_F") for r in hard_probe},separators=(",",":")),**row,**ratios))
        if "synthetic_target_sha256" in item:
            synthetic[key]=dict(sha256=item["synthetic_target_sha256"],source="dark + exact injected OLAT at evaluator GT intensity",
                                scale=item["scales"],weights=item["log_weights"],oracle=True,rank_only=True)
    for key in plan.A_POOLS:
        if not any(r["pool"]==key for r in observability):
            observability.append(dict(pool=key,status="blocked",reason=BLOCK_R))
    writers={"sparse-solver-trials.csv":sparse_rows,"sparse-iteration-trace.csv":trace,"atom-rank.csv":atom,
             "support-swap-margin.csv":margins,"sparse-dictionary-audit.csv":observability,"offline-native-Hard.csv":hard}
    for filename,rows in writers.items():
        write_csv(args.report/filename,rows)
    return sparse_rows,synthetic


def statuses(args,frozen,runs,sparse_rows,c_confirm,d_gate):
    def mark(row,phase,**additional):
        reason=row.get("reason","")
        return dict(phase=phase,id=row["id"],pool=row.get("pool"),case=row.get("case"),seed=row.get("seed"),
                    method=row.get("method"),status=row["status"],reason=reason,**additional)
    records=[mark(r,r["phase"]) for r in runs]
    r=e32.load(args.work/"R-gates.json")
    for key,q in r.items():
        records.append(dict(phase="R-native-repeat",id=key,pool=key,status="completed_pass" if q["passed"] else "blocked",
                            reason=BLOCK_R if not q["passed"] else ""))
    for key in plan.A_POOLS:
        if not r.get(key,{"passed":True})["passed"]:
            for arm in ("A0","A1","A2","A3"):
                records.append(dict(phase="A-near-support",id=f"{key}-{arm}",pool=key,method=arm,status="blocked",reason=BLOCK_R))
    for row in sparse_rows:
        records.append(dict(phase="B-offline-sparse",id=f"{row['pool']}-{row['method']}-{row['target_kind']}",pool=row["pool"],
             case=row["case"],seed=row["seed"],method=row["method"],status="completed_pass" if row["complete_K"] else "completed_fail",
             reason="complete fixed-K support; offline criterion" if row["complete_K"] else row["stop"]))
    b_gate=e32.load(args.work/"B-development-gate.json")
    for row in b_gate["pairs"]:
        i=row.get("baseline_id")
        if i and i.endswith("-A0"):
            records.append(dict(phase="B-development",id=i,pool=row["pool"],method="B0",status="reused",reason="Same freshly acquired A0 observation and native handoff"))
    if not r["stage256-3433"]["passed"]:
        for m in ("B0",b_gate["selected"]):
            records.append(dict(phase="B-development",id=f"stage256-3433-{m}",pool="stage256-3433",method=m,status="blocked",reason=BLOCK_R))
    if c_confirm["status"]=="not_triggered":
        for case in plan.CONFIRM_TRUTH:
            for seed in plan.CONFIRM_SEEDS:
                for method in ("B0",b_gate["selected"]):
                    records.append(dict(phase="B-independent-and-controls",id=f"{case}-{seed}-{method}",case=case,seed=seed,
                                        method=method,status="not_triggered",reason=c_confirm["reason"]))
        for key in plan.CONTROLS:
            records.append(dict(phase="B-independent-and-controls",id=key,pool=key,method=b_gate["selected"],
                                status="not_triggered",reason=c_confirm["reason"]))
    for key in plan.C_POOLS:
        records.append(dict(phase="C-exact-GT-repeat",id=key,pool=key,status="completed_pass",
                            reason="fixed three-view GT recapture passed; no L0 was required"))
    c_extra=e32.load(args.work/"C-Bstar-result.json")
    if c_extra["status"]=="not_triggered":
        for views in ("V11","V33"):
            records.append(dict(phase="C-Bstar",id=f"alchemist256-3509-{views}",status="not_triggered",reason="B* did not pass the natural development gate"))
    amp=e32.load(args.work/"A-native-amplitude-result.json")
    if not amp:
        records.append(dict(phase="A-native-amplitude",id="fixed-support-native-intensity",status="not_triggered",
                            reason="No A3 failure crossed both registered proxy discrepancy thresholds"))
    else:
        records.extend(dict(phase="A-native-amplitude",id=r["id"],pool=r["pool"],status="completed_pass" if r["status"]=="completed" else "blocked",
                            reason=r.get("reason","Completed the registered intensity-only diagnostic")) for r in amp)
    for r in d_gate["pairs"]:
        records.append(dict(phase="D-dual-start-pairs",id=r["pool"],pool=r["pool"],case=r["case"],seed=r["seed"],status=r["status"],reason=r.get("reason","")))
    historical=e32.table(plan.history_file("selection-ablation.csv"))
    historical+=e32.table(plan.history_file("natural-pool-selector.csv"))
    for r in historical:
        if r["selector"]=="S-HardTop8":
            records.append(dict(phase="B4-E35",id=r["id"],case=r["case"],seed=r["seed"],method="B4",status="reused",
                                reason="Historical E35 strong control on its own dictionary; recorded separately from matched E36 outcomes"))
    return records


def actual_budgets(args,rec,views):
    rows=[]
    for r in rec:
        data=dict(r,**views.get(r["id"],{}))
        if r.get("whole_budget_s") is not None:
            data["loading_s"]=r["total_seconds"]-r["whole_budget_s"]+r["candidate_pre_seconds"]
            data["native_setup_s"]=r["loading_and_native_setup_s"]-data["loading_s"]
        rows.append(data)
    return rows


def failure_ledger(data):
    rows=[]
    for r in data:
        if r["status"]=="completed_pass":
            reason="joint_physical_pass"
        elif r["status"]=="blocked":
            reason=r.get("reason") or "blocked_protocol"
        elif r["initial_bottleneck_position_cm"]>60:
            reason="outside_60cm_selected_neighborhood"
        elif r["initial_joint_match_count"]==r["k"]:
            reason="L0_failed_after_joint_physical_start"
        elif r["initial_bottleneck_position_cm"]<=5:
            reason="amplitude_or_assignment_mismatch_at_near_exact_start"
        else:
            reason="L0_incomplete_recovery_from_near_start"
        rows.append(dict(id=r["id"],phase=r["phase"],case=r["case"],pool=r["pool"],method=r["method"],status=r["status"],
            diagnostic=r["diagnostic"],interpretation=reason,stop=r.get("stop",""),candidate_status=r["candidate_status"],
            closest_start_cm=r.get("initial_bottleneck_position_cm"),final_bottleneck_cm=r.get("final_bottleneck_position_cm"),
            final_max_relative_intensity=r.get("final_max_relative_intensity"),initial_F=r.get("initial_Hard_F"),
            final_F=r.get("final_Hard_F"),proxy_raw=r.get("raw_proxy"),proxy_log=r.get("log_proxy"),
            kkt=r.get("nnls_kkt"),lower_hits=r.get("lower_hits"),upper_hits=r.get("upper_hits")))
    return rows


def paired_reporting(args,records):
    lookup={r["id"]:r for r in records}
    dev=e32.load(args.work/"B-development-gate.json")
    independent=e32.load(args.work/"B-independent-gate.json")
    def extend(row):
        value=dict(row)
        for prefix,ident in (("B0",row.get("baseline_id")),("alternative",row.get("alternative_id"))):
            if ident in lookup:
                source=lookup[ident]
                for label in ("raw","log","display"):
                    key=f"final_held_{label}_NRMSE"
                    value[f"{prefix}_{key}"]=source.get(key)
        return value
    pairs=[extend(r) for r in dev["pairs"]]
    if not any(row["pool"]=="stage256-3433" for row in pairs):
        pairs.append(dict(pool="stage256-3433",case=plan.STAGE,seed=3433,status="blocked",outcome="blocked",reason=BLOCK_R))
    write_csv(args.report/"natural-paired.csv",pairs)
    if independent["status"]=="not_triggered":
        independent_rows=[dict(case=case,seed=seed,status="not_triggered",reason=independent["reason"])
                          for case in plan.CONFIRM_TRUTH for seed in plan.CONFIRM_SEEDS]
        independent_rows.extend(dict(pool=key,status="not_triggered",reason=independent["reason"]) for key in plan.CONTROLS)
    else:
        independent_rows=[extend(r) for r in independent["pairs"]]
    write_csv(args.report/"independent-confirmation.csv",independent_rows)
    return dev,independent


def native_input_checks(args,starts):
    for start in starts:
        pose=bytes.fromhex(start["initial_xyzI_f32le_hex"])
        first=start["first_native_lm_evaluation"]
        first_pose=bytes.fromhex(first["xyzI_f32le_hex"])
        a=np.frombuffer(pose,dtype="<f4").reshape(-1,4)
        b=np.frombuffer(first_pose,dtype="<f4").reshape(-1,4)
        if (e32.sha(pose)!=start["initial_hash"] or e32.sha(first_pose)!=first["rig_hash"] or
            rig_hash(start["rig_native_parameters"])!=start["initial_hash"] or rig_hash(start["final"])!=start["final_hash"] or
            np.max(np.abs(a-b))>2e-6):
            raise ValueError(f"L0 exact input or decoded initial receipt changed: {start['id']}")
        first["max_position_component_delta_m"]=float(np.max(np.abs(a[:,:3]-b[:,:3])))
        first["max_intensity_delta"]=float(np.max(np.abs(a[:,3]-b[:,3])))


def package(args,frozen,starts,records,dictionaries,synthetic):
    directory=args.work
    output=args.report
    target_dir=directory/"blind/targets"
    model={}
    frames={}
    blind={}
    panels={}
    post={}
    evidence={}
    for name,data in dictionaries.items():
        root=directory/data["origin"]
        model[f"{name}/gram-fp64.npz"]=root/"derived/gram-fp64.npz"
        for item in ("frames.csv","pool.csv","scene.json","capture.json"):
            evidence[f"dictionaries/{name}/{item}"]=root/item
        representative={(native.PRIMARY,"complex512-3301"),(native.PRIMARY,"room-oracle-3319"),
                        (native.EXTRA,"alchemist256-3509"),(native.MULTI,"museum256-3541")}
        if (root.parent.name,root.name) in representative:
            frames[f"{name}/dark.f32"]=root/"dark.f32"
            nviews=len(data["views"])
            raw=native.fmap(root/"olat.f32",len(data["columns"]),nviews)
            delta=(raw[0]-native.fmap(root/"dark.f32",1,nviews)[0]).astype("<f4")
            sample=root/"derived/first-column.f32"
            signal=root/"derived/first-delta.f32"
            sample.write_bytes(raw[0].tobytes())
            signal.write_bytes(delta.tobytes())
            frames[f"{name}/column-0.f32"]=sample
            frames[f"{name}/delta-0.f32"]=signal
    for meta in (directory/"evaluator").glob("R-*-*"):
        if not meta.is_dir() or not meta.name[-1:].isdigit():
            continue
        for sub in meta.iterdir():
            if not sub.is_dir():
                continue
            for name in ("frames.csv","scene.json","pool.csv","capture.json"):
                evidence[f"R/{meta.name}/{sub.name}/{name}"]=sub/name
            if meta.name=="R-repeat-0" and sub.name in ("stage256-3433","museum256-3509"):
                panels[f"{sub.name}/startup.f32"]=sub/"startup.f32"
                panels[f"{sub.name}/dark.f32"]=sub/"dark.f32"
    truth_path=directory/"evaluator/gt.json"
    eval_files={"gt.json":truth_path}
    truth=e32.load(truth_path)
    case_synth=directory/"evaluator/synthetic"
    case_synth.mkdir(exist_ok=True)
    for key,entry in synthetic.items():
        study=trials.state(args,key)
        folder=directory/study["origin"]
        selected=study["nearest_support"]["ids"]
        raw=native.fmap(folder/"olat.f32",len(e32.table(folder/"pool.csv")))[:,0]
        dark=native.fmap(folder/"dark.f32",1)[0,0].astype(np.float64)
        with np.load(folder/"derived/gram-fp64.npz") as gram:
            norm=gram["column_norms"][selected]
        div=np.where(norm>=sparse.COLUMN_FLOOR,norm,1)
        weight=study["raw_weights"][0]
        weighted=((raw[selected]-dark)*weight)/div[:,None]
        a=np.array([l["intensity"]/2 for l in truth[study["case"]]])
        rgb=(dark+(a*div)@(weighted/weight)).astype("<f4").tobytes()
        if e32.sha(rgb)!=entry["sha256"]:
            raise ValueError(f"Synthetic target replay differs: {key}")
        file=case_synth/f"{key}.f32"
        file.write_bytes(rgb)
        eval_files[f"dictionary-synthetic/{key}.f32"]=file
    scope_map=dict(frozen["held"])
    if (directory/"B-new-held.json").is_file():
        scope_map.update(e32.load(directory/"B-new-held.json"))
    for case in sorted({x["case"] for x in starts}):
        ledger=directory/scope_map[case]["folder"]
        for name in ("scene.json","pixels.rgb","render.json","capture.json"):
            if (ledger/name).is_file():
                eval_files[f"held/{case}/{name}"]=ledger/name
    for stage in PHASE_SCHEDULES:
        schedule_dir=directory/"blind"/stage
        for row in records:
            if row["phase"]!=stage:
                continue
            field=schedule_dir/row["id"]
            for artifact in ("scene.json","draws.csv","scores.csv","result.json","error.txt"):
                path=field/artifact
                if path.is_file():
                    evidence[f"recovery/{stage}/{row['id']}/{artifact}"]=path
    for stage in ("B-offline-Hard",evaluator.PHASE,native.C_TARGETS):
        path=directory/"evaluator"/stage
        if not path.is_dir():
            continue
        for sub in path.iterdir():
            if not sub.is_dir():
                continue
            for name in ("capture.json","scene.json","error.txt"):
                if (sub/name).is_file():
                    evidence[f"evaluator/{stage}/{sub.name}/{name}"]=sub/name
    replay=[]
    for start in starts:
        if start["diagnostic"]:
            continue
        case=start["case"]
        cfg=frozen["configs"].get(case) or frozen["independent"][case]["config"]
        identity=start["case_id"]
        reference=target_dir/f"{identity}.rgb"
        if archive.hash_file(reference)!=start["target_hash"]:
            raise ValueError(f"Blind replay target changed: {identity}")
        blind[f"targets/{identity}.rgb"]=reference
        replay.append(plan.job(dict(cfg,target_hash=start["target_hash"]),start["id"],identity,tuple(start["views"]),
             method=start["method"],rig=start["rig_native_parameters"],seed=start["seed"],e36_scales=start["scales"],
             e36_pre_spent=start["e36_pre_spent"],e36_lm_limit=start["native_L0_limit"]))
    manifest=directory/"publish-replay.json"
    write_json(manifest,dict(role="e36-l0",tasks=replay))
    blind.update({"l0-replay.json":manifest,"optimizer-starts.jsonl":output/"optimizer-starts.jsonl"})
    diag=directory/"oracle-handoff.jsonl"
    write_jsonl(diag,[s for s in starts if s["diagnostic"]])
    eval_files["diagnostic-starts.jsonl"]=diag
    eval_files["C-observations.json"]=directory/"C-observations.json"
    evidence["R-native-S0.json"]=directory/"R-native-S0.json"
    evidence["R-numerics.json"]=directory/"R-numerics.json"
    evidence["A-native-amplitude-result.json"]=directory/"A-native-amplitude-result.json"
    old_scope=plan.ROOT/"docs/blackbox-e35-c/scene-source-lock.json"
    blind["publisher-source-lock.json"]=old_scope
    black=directory/"publish-blind-input-hashes.json"
    write_json(black,dict(schema=SCHEMA,L0=e32.BASE,starts=len(replay),sha256={k:archive.hash_file(v) for k,v in blind.items()}))
    blind["manifest.json"]=black
    result={}
    for name,files in (("native-receipts.zip",evidence),("dictionary-grams.zip",model),("dictionary-native-samples.zip",frames|panels),
                       ("optimizer-blind-handoff.zip",blind),("independent-evaluator.zip",eval_files)):
        path=output/name
        zip_files(path,files)
        with zipfile.ZipFile(path) as check:
            if check.testzip() is not None or set(check.namelist())!=set(files):
                raise ValueError(f"Invalid bundle: {path}")
        if path.stat().st_size>95*1024*1024:
            raise ValueError(f"Git evidence file exceeds the scoped size bound: {path}")
        result[name]=dict(sha256=archive.hash_file(path),members=len(files),bytes=path.stat().st_size)
    return result


def write_readme(args,rec,gates,dictionaries):
    r,a,b,c,d=(gates[x] for x in "RABCD")
    primary=[x for x in rec if x["phase"]!="D-fixed-dual-start"]
    closest=[x for x in primary if x["phase"]=="A-near-support" and x.get("final_bottleneck_position_cm") is not None and x["method"]!="A0"]
    nearest=min(closest,key=lambda x:x["final_bottleneck_position_cm"])
    lines=[
        "# E36-C · 稀疏候选恢复与观测诊断","",
        f"复用 E35-C `{plan.E35[:7]}` 的目标和位置顺序。Unity 2022.3.62f3c1、URP 14.0.12、D3D11、Forward+、448×256 线性 HDR、白色 Point。"
        f"冻结 E31 L0 `{e32.BASE[:7]}`。物理通过要求一对一联合满足位置 ≤5 cm 和强度相对误差 ≤5%，由 Unity 保证灯位和强度合法。",
        "",
        f"记录 {gates['native_arms']} 个实际原生恢复臂和 {len(dictionaries)} 个实际采集的字典批次。"
        "单臂端到端时限 300 s，候选开发上限 90 s，60 s 单列告警。评估图和共享列各自记账。",
        "",
        "## R 重拍与求解正确性","",
        "| 样本 | 正式复拍比较 | 冷启动异常 | 哈希变化 | 门槛 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for key,x in r["repeatability"].items():
        lines.append(f"| {key} | {x['tests']-x['failures']}/{x['tests']} | {x['startup_anomalies']} | {x['post_warm_hash_flips']} | {'通过' if x['passed'] else '阻断'} |")
    numeric=r["numeric"]
    lines.extend([
        "",
        "每个样本包含无灯、8 个固定 OLAT 位置和完整多灯 Hard，第一次进程内三轮，另有两次独立 Unity 初始化。"
        "阈值为相对 Raw L2 ≤1e−5 且对冻结目标的 Log F 变化 ≤1e−10。"
        "Inside Stage 4 次超阈值，隔离复跑后同样有 4 次超阈值。该池的近邻阶梯和开发配对标为阻断。",
        f"可枚举小字典验证了 {numeric['enumerated']} 个有效三原子集合，Raw 残差和 Gram 形式最大误差为 {numeric['explicit_vs_gram_max']:.2g}。"
        "有界拟合覆盖零列、弱列、重复列与强度饱和。两组单视角、一组三视角的 S0 原生回归，选中 ID 和强度均一致。",
        "",
        "[重拍逐列](dictionary-repeat.csv) · [全量字典哈希](dictionary-index.json) · [FP64 Gram](dictionary-grams.zip) · [原生帧样例](dictionary-native-samples.zip)",
        "",
        "## A 自然近邻 Oracle 与字典可辨识性","",
        "| 固定近邻梯级 | 通过 / 完成 |",
        "| --- | ---: |",
    ])
    for arm,label in (("A0","S0"),("A1","瓶颈一对一 + GT 强度"),("A2","同位置 + Raw bounded NNLS"),("A3","同位置 + Signed-Log bounded 拟合")):
        x=a[arm]
        lines.append(f"| {arm} {label} | {x['physical_pass']}/{x['completed']} |")
    lines.extend([
        "",
        f"近邻阶梯最接近的末值来自 {nearest['pool']} 的 {nearest['method']}，瓶颈位置误差为 {nearest['final_bottleneck_position_cm']:.2f} cm，"
        f"Hungarian 配对最大相对强度误差为 {nearest['final_max_relative_intensity']:.1%}。"
        "结果把这些固定近邻起点的 L0 吸引域纳入失败归因。A1–A3 单列为诊断。",
        f"原生幅值-only 额外诊断触发数为 {a['native_amplitude_controls']}。"
        "逐列替换的 Raw 分数使用完整的有界重拟合，Log 分数基于同一振幅作全分辨率映射。"
        "分差用同一 GT 重拍中最大目标波动复核，比率计算采用 1e−15 的数值下限。",
        "每个池的原生 Hard 探针包含最近支撑、S0 与最多两个替换支撑。",
        "",
        "[近邻阶梯与逐灯误差](near-support-oracle.csv) · [范数、谱与相关性](sparse-dictionary-audit.csv) · [S0 插入排名](atom-rank.csv) · [替换分差](support-swap-margin.csv)",
        "",
        "## B 固定 K 非负稀疏求解","",
        "| 方法 | 自然拟合阶段近邻改善 | 严重回退 | 原生 Hard 改善 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for x in b["selection"]["comparison"]:
        lines.append(f"| {x['method']} | {x['gains']} | {x['serious_regressions']} | {x['hard_wins']} |")
    lines.extend([
        "",
        f"按冻结规则选择 {b['development']['selected']} 作为开发验证臂。自然配对胜、负、平分别为 "
        f"{b['development']['natural_win']}、{b['development']['natural_loss']}、{b['development']['natural_tie']}。"
        f"独立确认和 K2/K3 控制状态为 `{b['confirmation_status']}`。",
        f"默认选择器为 {'已通过留存验收的稀疏候选' if b['promote'] else 'S0'}。B1 是穷举单次加入后重拟合，"
        "B2 和 B3 采用同一归一化稀疏投影结构，分别使用 Raw 与 Signed-Log。"
        "每个方法只交付一个完整灯阵。E35 HardTop8 为历史参照，另有同轮共享字典的配对数据。",
        "",
        "| 方法 | 合成精确 Support | 真实 Hard 目标精确 Support |",
        "| --- | ---: | ---: |",
    ])
    for m,x in b["injected_exact_support"].items():
        lines.append(f"| {m} | {x['synthetic_exact']}/{x['synthetic_n']} | {x['real_exact']}/{x['real_n']} |")
    lines.extend([
        "",
        "[真实及合成求解](sparse-solver-trials.csv) · [逐轮投影和更新](sparse-iteration-trace.csv) · [自然配对](natural-paired.csv) · [独立确认状态](independent-confirmation.csv)",
        "",
        "## C 固定视角 2×2 与近扰动","",
        "| 场景 / 种子 | V11 | V31 | V13 | V33 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for key,vs in c["physical_by_pool"].items():
        lines.append(f"| {key} | "+" | ".join(str(vs.get(m,"阻断")) for m in ("V11","V31","V13","V33"))+" |")
    lines.extend([
        "",
        "Vij 中 i 是 Candidate 视角数，j 是 L0 视角数。三个视角共享 T0 原始帧、候选位置和 T0 OLAT 列。"
        "L0 初值与迭代在各视角的原尺度下等价归一至同一辐亮度单位，原 C3 GPU 核和 LM 代码沿用冻结版本。"
        "Room 第二个新增训练相机的初选与柜体碰撞，正式相机在选择或恢复前按几何预审重新登记。"
        "原留出相机独立评价。",
        "",
        f"精确位置 bounded NNLS 和 20 cm 近扰动共 {c['diagnostic_arms']} 个 L0 对照。"
        f"Alchemist 近扰动的物理成功数为单视角 {c['alchemist_perturb_1v']}、三视角 {c['alchemist_perturb_3v']}。"
        "相机级与最坏 Raw、Log、Display NRMSE 以及共同相机帧预算检查点随表归档。",
        "",
        "[因子对照](view-factorial.csv) · [视角可辨识性](view-observability.csv) · [相机预算检查点](view-checkpoints.csv) · [独立逐帧保真度](view-fidelity.csv)",
        "",
        "## D 条件低成本双初值","",
    ])
    if d["status"]=="completed":
        outcome=d["outcome"]
        lines.extend([
            f"正式对照的胜、负、平分别为 {outcome.get('win',0)}、{outcome.get('loss',0)}、{outcome.get('tie',0)}，"
            f"另有 {outcome.get('blocked',0)} 组阻断。固定 U256 字典并比较其前 64 列和全池 S0 两个起点，每支 L0 上限 120 s。"
            f"最低训练 Hard 选错有物理通过的支路次数为 {d['rank_reversals']}。",
            f"按净增和控制门槛，双初值基线{'保留' if d['retain'] else '本轮未达到保留条件'}。 [逐支路结果](dual-start-paired.csv)",
        ])
    else:
        lines.append("稀疏候选已通过前置独立确认，双初值阶段标为未触发。")
    lines.extend([
        "",
        "## 复现与交接","",
        "沿用现有 Light 工程及 E34、E35 的固定场景依赖。Museum 与 Alchemist 使用 E35 已登记的静态 URP 材质适配。"
        "完整原始 OLAT 和暗帧放在本地 E36 工作目录，完整差分列另有无损压缩档。远端归档包含逐列 SHA、FP64 Gram、原生样例和抓取脚本。",
        "",
        "~~~powershell",
        "python mvp/blackbox_e36c.py all --unity <Unity.exe> --spec <E36-C_candidate_sparse_recovery_requirements.md>",
        "~~~",
        "",
        "开始回放时，盲包提供训练 RGB、L0 入参及 `l0-replay.json`。实际交付参数与 L0 规范化后的首帧参数分别保存为原生 float32 与 SHA。"
        "评估包保存 GT、留出目标和诊断起点。",
        "",
        "[状态台账](manifest-status.csv) · [时延与图像预算](trial-budget.csv) · [失败归因](failure-ledger.csv) · [实际灯阵](actual-lamps.jsonl) · "
        "[优化盲包](optimizer-blind-handoff.zip) · [独立评估包](independent-evaluator.zip) · [验收和 SHA](manifest.json)",
        "",
    ])
    (args.report/"README.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")


def summarize(args,records,sparse_rows,dictionary):
    repeat=e32.load(args.work/"R-gates.json")
    numerics=e32.load(args.work/"R-numerics.json")
    a={label:dict(completed=sum(r["status"] in ("completed_pass","completed_fail") for r in records if r["phase"]=="A-near-support" and r["method"]==label),
                  physical_pass=sum(r.get("final_pass_physical",0) for r in records if r["phase"]=="A-near-support" and r["method"]==label))
       for label in ("A0","A1","A2","A3")}
    a["native_amplitude_controls"]=len(e32.load(args.work/"A-native-amplitude-result.json"))
    b_confirm=e32.load(args.work/"B-independent-gate.json")
    comparison={}
    for method in sparse.METHODS:
        row={}
        for mode in ("synthetic","real"):
            cluster=[r for r in sparse_rows if r["target_kind"]==mode and r["oracle"] and r["method"]==method and r["pool"] in plan.ORACLE_POOLS]
            row[mode+"_n"]=len(cluster)
            row[mode+"_exact"]=sum(r.get("exact_support_count")==7 for r in cluster)
        comparison[method]=row
    physical=defaultdict(dict)
    for row in records:
        if row["phase"]==cviews.FACTOR:
            physical[row["pool"]][row["method"]]=row.get("final_pass_physical","阻断")
    c=dict(physical_by_pool=physical,diagnostic_arms=sum(r["phase"]==cviews.DIAGNOSTICS for r in records),
           alchemist_perturb_1v=sum(r.get("final_pass_physical",0) for r in records if r["method"].startswith("perturb-") and r["method"].endswith("-v1")),
           alchemist_perturb_3v=sum(r.get("final_pass_physical",0) for r in records if r["method"].startswith("perturb-") and r["method"].endswith("-v3")))
    dual=e32.load(args.work/"D-two-start-gate.json")
    d={k:v for k,v in dual.items() if k not in ("rows","starts","scheduled")}
    d["rank_reversals"]=sum(x.get("branch_rank_reversal",0) for x in d["pairs"])
    return dict(R=dict(repeatability=repeat,numeric=numerics,native_S0=e32.load(args.work/"R-native-S0.json")),A=a,
                B=dict(selection=e32.load(args.work/"B-method-lock.json"),development=e32.load(args.work/"B-development-gate.json"),
                       confirmation_status=b_confirm["status"],promote=b_confirm.get("promote",False),injected_exact_support=comparison),
                C=c,D=d,native_arms=sum(bool(r.get("initial_hash")) for r in records),
                camera_images=dict(actual_OLAT=sum(x["capture"]["olat_images"] for x in dictionary.values()),
                    native_dictionaries=sum(x["capture"]["images"] for x in dictionary.values()),
                    LM=sum(r.get("lm_images",0) for r in records),recovery_total=sum(r.get("total_images",0) for r in records),
                    independent_retakes=sum(r.get(f"{stage}_retake_images_evaluator",0) for r in records for stage in ("initial","final"))))


def report(args,frozen,truth):
    rec,starts=evaluator.recovery_rows(args)
    native_input_checks(args,starts)
    view_data=e32.load(args.work/"view-fidelity.json")
    records=actual_budgets(args,rec,view_data["arm_metrics"])
    if len(starts)!=sum(bool(r.get("initial_hash")) for r in records) or len({r["id"] for r in records})!=len(records):
        raise ValueError("Inconsistent recovery results or injected pose inventory")
    write_jsonl(args.report/"actual-lamps.jsonl",starts)
    write_jsonl(args.report/"optimizer-starts.jsonl",[r for r in starts if not r["diagnostic"]])
    write_csv(args.report/"trial-budget.csv",records)
    failures=failure_ledger(records)
    if not e32.load(args.work/"R-gates.json")["stage256-3433"]["passed"]:
        failures.append(dict(pool="stage256-3433",phase="R-and-paired",status="blocked",interpretation=BLOCK_R))
    write_csv(args.report/"failure-ledger.csv",failures)
    near=[r for r in records if r["phase"]=="A-near-support"]
    for r in near:
        study=trials.state(args,r["pool"])
        r.update(min_bottleneck_pool_cm=study["nearest_support"]["bottleneck_cm"],
            matched_ids_at_min_bottleneck=semis(study["nearest_support"]["ids"]),
            paired_nearest_cm=semis(study["nearest_support"]["errors_cm"]),**{k:v for k,v in study["pool"].items()})
    if not any(row["pool"]=="stage256-3433" for row in near):
        near.extend(dict(pool="stage256-3433",case=plan.STAGE,seed=3433,method=label,status="blocked",reason=BLOCK_R)
                    for label in ("A0","A1","A2","A3"))
    write_csv(args.report/"near-support-oracle.csv",near)
    fact=[r for r in records if r["phase"] in (cviews.FACTOR,cviews.DIAGNOSTICS,"C-Bstar")]
    write_csv(args.report/"view-factorial.csv",fact)
    write_csv(args.report/"view-fidelity.csv",view_data["view_rows"])
    write_csv(args.report/"view-checkpoints.csv",cviews.checkpoints(args,[r for r in fact if r["phase"]==cviews.FACTOR],truth))
    obs=e32.load(args.work/"C-factor-configs.json")
    viewrows=[]
    for key,configs in obs.items():
        for condition,values in configs.items():
            for v in values["observations"]["views"]:
                viewrows.append(dict(pool=key,condition=condition,view=v["view"],scale=v["scale"],raw_weight=v["raw_weight"],
                                     log_weight=v["log_weight"],relative_column_norms=semis(v["column_norms"]),
                                     singular_values=semis(v["normalized"]["singular_values"]),weakest_vector=semis(v["weak_vector"]),
                                     finite_diff_gradient_error=values["numeric"]["log_gradient_delta"]))
    write_csv(args.report/"view-observability.csv",viewrows)
    _,confirm=paired_reporting(args,records)
    dual=e32.load(args.work/"D-two-start-gate.json")
    write_csv(args.report/"dual-start-paired.csv",dual["pairs"] or [dict(status="not_triggered")])
    hard=e32.load(args.work/"B-hard-result.json")
    sparse_rows,synthetic=analysis_tables(args,frozen,hard)
    status_records=statuses(args,frozen,records,sparse_rows,confirm,dual)
    write_csv(args.report/"manifest-status.csv",status_records)
    dictionary=archive.index_all(args)
    write_json(args.report/"dictionary-index.json",dict(schema=SCHEMA,dictionaries=dictionary,
               synthetic_target_index=synthetic,raw_local_root="results/e36c",archives="Full dictionaries local; public evidence has per-column hashes, FP64 matrices and native samples."))
    gate=summarize(args,records,sparse_rows,dictionary)
    write_json(args.report/"gates.json",gate)
    uploads=package(args,frozen,starts,records,dictionary,synthetic)
    write_readme(args,records,gate,dictionary)
    scope=[args.project/"Assets/LightingMvp/Editor"/x for x in ("E32CandidateExperiment.cs","E32CandidateLm.cs","E36CandidateCapture.cs")]
    scope+=sorted((plan.ROOT/"mvp").glob("blackbox_e36c*.py"))
    normalized=lambda x:x.replace(b"\r\n",b"\n")
    sources={x.relative_to(plan.ROOT).as_posix():e32.sha(normalized(x.read_bytes())) for x in scope}
    if args.code_commit:
        for path,digest in sources.items():
            if e32.sha(normalized(e32.git("show",f"{args.code_commit}:{path}")))!=digest:
                raise ValueError(f"Code commit SHA differs: {path}")
    anchor=b"private static Lm.TrustResult Refine"
    lm=scope[1].relative_to(plan.ROOT).as_posix()
    if normalized(e32.git("show",f"{plan.E35}:{lm}")).split(anchor,1)[1]!=normalized(scope[1].read_bytes()).split(anchor,1)[1]:
        raise ValueError("Frozen L0 Refine source changed")
    identity=[dict(id=r["id"],scene=r["scene_hash"],case=r["case"],camera=r["camera_sha256"],target=r["target_hash"],
                   dictionary=r["dictionary_origin"],initial=r["initial_hash"],first_L0=r["first_native_lm_evaluation"]["rig_hash"],final=r["final_hash"])
              for r in starts]
    write_json(args.report/"manifest.json",dict(schema=SCHEMA,code_commit=args.code_commit,E35=plan.E35,E34=plan.E34,L0=e32.BASE,
        preregistration=e32.load(args.work/"preregistration.json"),conditional_policy=e32.load(args.work/"conditional-policy.json"),
        camera_amendment=e32.load(args.work/"C-camera-calibration.json"),multiview_observations=e32.load(args.work/"C-observations.json"),
        frozen_renderer=e32.provenance(args.project),sources=sources,native_arms=gate["native_arms"],statuses=Counter(r["status"] for r in status_records),
        identities=identity,archives=uploads,artifacts={p.name:archive.hash_file(p) for p in sorted(args.report.iterdir()) if p.is_file() and p.name!="manifest.json"}))
    print("E36-C publish-ready:",gate["native_arms"],"verified recoveries;",len(dictionary),"dictionaries;",len(starts),"handoff states.",flush=True)
