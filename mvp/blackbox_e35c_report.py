"""Validate E35-C receipts, compute the registered decisions, and package the handoff."""

from collections import Counter
import struct
import zipfile

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import rig_hash
from blackbox_e32c_report import write_csv
from blackbox_e33c_report import write_json, zip_files
from blackbox_e34c_experiments import write_jsonl
from blackbox_e35c import E34, SELECTORS, point_key, values, verified_reference
import blackbox_e35c_scene as scene

BATCH_COUNTS = {"A-preflight":4, "A-support":12, "B-scale":12, "C-natural-validated":6, scene.VALIDATED:24}
NATIVE_FILES = ("scene.json", "result.json", "scores.csv", "draws.csv", "candidate-timing.csv",
                "online-pool.csv", "selected.csv", "e35-budget.csv", "support-rerank.csv",
                "memory.csv", "proposal-trace.csv")


def trial_origin(args, row):
    root = "evaluator/oracle" if row["oracle_diagnostic"] else "blind"
    return args.work / root / row["phase"] / row["id"]


def collect(args):
    trials, starts, ranks = [], [], []
    for batch, count in BATCH_COUNTS.items():
        data = e32.load(args.work/f"{batch}-collected.json")
        if len(data["trials"]) != count or len(data["starts"]) != count or len(data["ranks"]) != 2*count:
            raise ValueError(f"Incomplete E35-C matrix {batch}")
        trials.extend(data["trials"])
        starts.extend(data["starts"])
        ranks.extend(data["ranks"])
    lookup = {r["id"]:r for r in trials}
    if len(lookup) != 58:
        raise ValueError("E35-C has duplicate native trial IDs")
    for start in starts:
        row = lookup[start["id"]]
        start["source"] = row["source"] = "E35-C"
        native = trial_origin(args,row)
        chosen = e32.table(native/"selected.csv")
        pool = e32.table(native/"online-pool.csv")
        winner = [s for s in e32.table(native/"scores.csv") if s["stage"]=="support_hard_rerank" and
                  abs(float(s["F"])-row["initial_Hard_F"])<=1e-12]
        first = start["first_native_lm_evaluation"]
        incoming_bytes=bytes.fromhex(start["initial_xyzI_f32le_hex"])
        incoming = np.array(list(struct.iter_unpack("<4f",incoming_bytes)))
        first_bytes=bytes.fromhex(first["xyzI_f32le_hex"])
        decoded=np.array(list(struct.iter_unpack("<4f",first_bytes)))
        difference=np.abs(incoming-decoded).max(axis=0)
        hard_winner=any(struct.pack("<"+"f"*incoming.size,*map(float,r["rig_xyzI"].split(";")))==incoming_bytes for r in winner)
        if not (native/"complete").is_file() or not hard_winner or first["rig_hash"] != e32.sha(first_bytes) or \
           max(difference)>2e-6 or abs(first["F"]-row["initial_Hard_F"])>2e-6 or \
           e32.sha(incoming_bytes)!=start["initial_hash"] or rig_hash(start["rig_native_parameters"]) != start["initial_hash"] or \
           rig_hash(start["final"]) != start["final_hash"]:
            raise ValueError(f"L0 handoff mismatch: {row['id']}")
        start["first_native_lm_evaluation"]["max_position_component_delta_m"]=float(max(difference[:3]))
        start["first_native_lm_evaluation"]["max_power_delta"]=float(difference[3])
        start["first_native_lm_evaluation"]["objective_abs_delta"]=abs(first["F"]-row["initial_Hard_F"])
        for lamp, picked in zip(start["rig_native_parameters"],chosen,strict=True):
            i = int(picked["index"])
            if point_key(lamp["p"][d] for d in "xyz") != point_key(values(pool[i])):
                raise ValueError(f"L0 received a different selected lamp: {row['id']}/{i}")
        row["actual_selected_lamps_verified"] = len(chosen)
    return trials, starts, ranks


def paired_rows(trials):
    metrics = ("initial_bottleneck_position_cm","initial_max_relative_intensity","initial_Raw_NRMSE","initial_Log_NRMSE",
               "initial_Display_NRMSE","initial_Hard_F","final_pass_physical","final_Hard_F","final_Hungarian_max_position_cm",
               "final_max_relative_intensity","initial_held_log_NRMSE","initial_held_raw_NRMSE","initial_held_display_NRMSE",
               "final_held_log_NRMSE","final_held_raw_NRMSE","final_held_display_NRMSE","candidate_seconds","lm_seconds",
               "total_seconds","total_images","candidate_images","lm_images","position_generation_s","dictionary_capture_s",
               "dictionary_compute_s","selection_s","hard_rerank_s","olat_images","hard_rerank_images",
               "initial_retake_images_evaluator","final_retake_images_evaluator","dictionary_sha256","pool_digest","prefix_64",
               "candidate_standalone_upper_s","reused_olat_columns",
               *(f"pool_{m}_{r}" for r in (20,30,60,100) for m in ("recall","match","full")))
    pairs = []
    for a,b in zip(trials[::2],trials[1::2],strict=True):
        common = ("geometry","case","seed","k","target_hash","scene_hash","camera_sha256","held_target_sha256")
        if any(a[k]!=b[k] for k in common) or (a["method"],b["method"])!=("U64","G0") or a["prefix_64"]!=b["prefix_64"]:
            raise ValueError(f"Unmatched geometry pair: {a['id']}")
        a_pass,b_pass = a["final_pass_physical"],b["final_pass_physical"]
        row = {k:a[k] for k in common}
        row.update(source="E35-C", same_prefix_positions_and_columns=1, shared_prefix_replay=a["shared_prefix_replay"], new_pass=int(b_pass>a_pass),
                   new_fail=int(b_pass<a_pass), outcome="win" if b_pass>a_pass else "loss" if b_pass<a_pass else "tie")
        for label, trial in (("U64",a),("G0",b)):
            row.update({f"{label}_{key}":trial.get(key,0) for key in metrics})
        pairs.append(row)
    old = e32.table(verified_reference("new-scene-paired.csv"))
    if len(pairs)!=12 or len(old)!=4:
        raise ValueError("Expected 12 new pairs and 4 frozen Inside Stage pairs")
    for row in old:
        row.update(geometry="inside-stage",source="E34-C",outcome="win" if int(row["new_pass"]) else "loss" if int(row["new_fail"]) else "tie")
    return pairs+old


def decide_d(rows):
    passes = {a:sum(int(r[f"{a}_final_pass_physical"]) for r in rows) for a in ("U64","G0")}
    median = {a:float(np.median([float(r[f"{a}_initial_bottleneck_position_cm"]) for r in rows])) for a in passes}
    improvement = (median["U64"]-median["G0"])/max(median["U64"],1e-9)
    outcome = Counter(r["outcome"] for r in rows)
    seconds = max(float(r.get("G0_candidate_standalone_upper_s",r["G0_candidate_seconds"])) for r in rows)
    keep = seconds<=60 and (passes["G0"]>passes["U64"] or
                            passes["G0"]==passes["U64"] and improvement>=.20 and outcome["loss"]==0)
    return dict(pairs=len(rows), passes=passes, outcome={name:outcome[name] for name in ("win","loss","tie")},
                median_bottleneck_cm=median, median_relative_improvement=improvement,
                G0_candidate_max_seconds=seconds, retain_G0=keep)


def decide_e(ranks):
    groups = [(a,[r for r in ranks if r["selector"]==a and r["diagnostic"] and r["shortlist"]>1])
              for a in SELECTORS[1:]]
    groups.append(("all_oracle_nontrivial",[r for _,g in groups for r in g]))
    summaries = []
    for label, group in groups:
        for predictor in ("log_proxy_F","raw_proxy_F"):
            region = [r for r in group if r["predictor"]==predictor]
            summaries.append(dict(selector=label,predictor=predictor,trials=len(region),
                comparable_pairs=sum(r["comparable_pairs"] for r in region),inversions=sum(r["inversions"] for r in region),
                exact_top1=sum(r["top1_exact"] for r in region),native_tied_top1=sum(r["top1_F_tie"] for r in region),
                hard_images=sum(r["hard_images"] for r in region),hard_seconds=sum(r["hard_seconds"] for r in region)))
    return summaries


def ledger(trials,ranks,geometry):
    geometry_by_id = Counter(r["id"] for r in geometry if r["collider_legal"]!="True" or int(r["inside_closed"]) or int(r["sphere_intersects"]))
    ranking = {r["id"]:r for r in ranks if r["predictor"]=="log_proxy_F"}
    rows = []
    for r in trials:
        inadequate = not r["pool_full_60"]
        lost = bool(r["pool_full_60"] and r["initial_bottleneck_position_cm"]>60)
        bad_i = bool(r["initial_bottleneck_position_cm"]<=5 and not r["initial_pass_physical"])
        branch = ranking[r["id"]]
        hard_changed = not branch["top1_F_tie"]
        if r["final_pass_physical"]:
            cause = "physical_pass"
        elif inadequate:
            cause = "pool_coverage_lacks_complete_60cm_match"
        elif lost:
            cause = "selected_set_lost_available_60cm_coverage"
        elif bad_i:
            cause = "intensity_mismatch_with_correct_positions"
        elif r["initial_pass_physical"]:
            cause = "L0_failed_after_physical_start"
        else:
            cause = "L0_did_not_recover_from_nonphysical_start"
        rows.append(dict(id=r["id"], phase=r["phase"], case=r["case"], seed=r["seed"], k=r["k"], selector=r["selector"],
          diagnostic=r["oracle_diagnostic"], source="E35-C", primary_observation=cause, pool_missing_60=int(inadequate),
          selected_set_lost_available_60cm_coverage=int(lost), initial_intensity_mismatch_at_5cm=int(bad_i),
          hard_changed_proxy_choice=int(hard_changed), hard_comparable_pairs=branch["comparable_pairs"],
          nnls_converged=r["nnls_converged"], nnls_kkt=r["nnls_kkt"], lower_hits=r["lower_hits"], upper_hits=r["upper_hits"],
          initial_physical=r["initial_pass_physical"], final_physical=r["final_pass_physical"], stop=r["stop"],
          pool_bottleneck_cm=r["pool_bottleneck_cm"], initial_bottleneck_cm=r["initial_bottleneck_position_cm"],
          initial_I_rel_max=r["initial_max_relative_intensity"], final_pos_cm=r["final_bottleneck_position_cm"],
          final_I_rel_max=r["final_max_relative_intensity"], selected_or_final_mesh_hits=geometry_by_id[r["id"]],
          full_geometry_audit=int(r["phase"] in (scene.BATCH,scene.RECAPTURE)), initial_Hard_F=r["initial_Hard_F"], final_Hard_F=r["final_Hard_F"]))
    return rows


def package(args,trials,starts,configs):
    out, work = args.report, args.work
    evaluator = work/"evaluator"
    online = work/"blind"
    evidence, blind, truth = {}, {}, {"D-frozen-gt.json":evaluator/"D-frozen-gt.json"}
    identities = e32.load(work/"D-target-identities.json")
    write_json(out/"scene-source-lock.json",e32.load(work/"D-scene-source-lock.json"))
    write_json(out/"fixed-geometry-fixtures.json",dict(profiles={k:v["profile"] for k,v in configs.items()}, targets=identities))
    replay = []
    online_ids = {r["case"]:r["target_hash"] for r in trials if not r["oracle_diagnostic"]}
    for name,digest in online_ids.items():
        path = online/"targets"/f"{name}.rgb"
        if e32.sha_file(path)!=digest:
            raise ValueError(f"Blind target digest changed: {name}")
        blind["targets/"+path.name] = path
    for s in starts:
        if s["oracle_diagnostic"]:
            continue
        case = s["case_id"]
        profile = configs.get(s["scene"],{}).get("profile")
        if s["scene"]=="inside-stage":
            profile=e32.load(verified_reference("scene-source-lock.json"))["profile"]
        job=dict(id=s["id"],case_id=case,scene=s["scene"],scene_hash=s["scene_hash"],views=[0],k=s["k"],
                 method="lm-only",rig=s["rig_native_parameters"],target_hash=s["target_hash"],seed=s["seed"])
        if profile:
            job["external_scene"]=profile
        replay.append(job)
    write_json(work/"l0-replay.json",dict(role="run",tasks=replay))
    blind.update({"l0-replay.json":work/"l0-replay.json","scene-source-lock.json":out/"scene-source-lock.json",
                  "fixed-geometry-fixtures.json":out/"fixed-geometry-fixtures.json","optimizer-starts.jsonl":out/"optimizer-starts.jsonl"})
    for r in trials:
        native = trial_origin(args,r)
        for file in NATIVE_FILES:
            evidence[f"{r['id']}/{file}"] = native/file
        lamp_receipt = native/"authored-lights.csv"
        if lamp_receipt.is_file():
            evidence[f"{r['id']}/{lamp_receipt.name}"]=lamp_receipt
    for ident in identities:
        for phase in (scene.TRAIN,scene.HELD):
            for file in ("scene.json","render.json","response.csv"):
                truth[f"{phase}/{ident}/{file}"]=evaluator/phase/ident/file
        truth[f"{scene.HELD}/{ident}/pixels.rgb"]=evaluator/scene.HELD/ident/"pixels.rgb"
    for r in trials:
        if r["phase"] in (scene.BATCH,scene.RECAPTURE):
            for stage in ("initial","final"):
                ident=f"{r['id']}-{stage}"
                local=evaluator/scene.RET/ident
                for file in ("render.json","scene.json"):
                    evidence[f"{scene.RET}/{ident}/{file}"]=local/file
    archives={}
    for name,files in (("native-evidence.zip",evidence),("optimizer-blind-handoff.zip",blind),("new-geometry-evaluator.zip",truth)):
        path=out/name
        zip_files(path,files)
        with zipfile.ZipFile(path) as zip_file:
            if set(files)!=set(zip_file.namelist()) or zip_file.testzip() is not None:
                raise ValueError(f"Corrupt experiment archive {name}")
        archives[name]=dict(sha256=e32.sha_file(path),members=len(files))
    return archives


def source_hashes(args):
    names=("E32CandidateExperiment.cs","E32CandidateLm.cs","E32CandidatePool.cs","E33CandidateSelection.cs",
           "E33CandidateExperiment.cs","E34CandidateGeometry.cs","E34CandidateScene.cs","E35CandidateScene.cs","E35CandidateSelection.cs")
    files=[args.project/"Assets/LightingMvp/Editor"/n for n in names]+sorted((e32.ROOT/"mvp").glob("blackbox_e35c*.py"))
    normalized=lambda b:b.replace(b"\r\n",b"\n")
    base=e32.git("show",f"{E34}:Light/Assets/LightingMvp/Editor/E32CandidateLm.cs")
    current=files[1].read_bytes()
    anchor=b"private static Lm.TrustResult Refine"
    if normalized(base).split(anchor,1)[1] != normalized(current).split(anchor,1)[1]:
        raise ValueError("Frozen L0 Refine body changed")
    result={str(p.relative_to(e32.ROOT)).replace("\\","/") if e32.ROOT in p.parents else f"Light/Assets/LightingMvp/Editor/{p.name}":
            e32.sha(normalized(p.read_bytes())) for p in files}
    code_commit=getattr(args,"code_commit",None)
    if code_commit:
        for path,digest in result.items():
            if e32.sha(normalized(e32.git("show",f"{code_commit}:{path}")))!=digest:
                raise ValueError(f"Code commit differs from the run sources: {path}")
    return result


def finish(args,hist):
    if args.phase!="report":
        configs,truth=scene.frozen_fixtures(args)
        scene.run_geometry(args,configs,truth)
    else:
        configs=e32.load(args.work/"D-fixtures.json")
    trials,starts,ranks=collect(args)
    d=[r for r in trials if r["phase"] in (scene.BATCH,scene.RECAPTURE)]
    pairs=paired_rows(d)
    geometry=e32.table(args.report/"d-geometry-acquired.csv")
    gates=dict(A=e32.load(args.work/"A-gates.json"),B=e32.load(args.work/"B-gate.json"),
               C=e32.load(args.work/"C-gate.json"),D={"combined":decide_d(pairs)},E=decide_e(ranks))
    for group in sorted({r["geometry"] for r in pairs}):
        gates["D"][group]=decide_d([r for r in pairs if r["geometry"]==group])
    base,*extended=gates["B"]["metrics"]
    gates["B"]["qualifying_sizes"]=[r["queries"] for r in extended if r["complete_60"]>base["complete_60"] and r["successes"]>base["successes"]]
    gates["D"]["audit"] = dict(selected_positions=sum(x["phase"]=="selected" for x in geometry),
                               final_positions=sum(x["phase"]=="final" for x in geometry),
                               collider_illegal=sum(x["collider_legal"]!="True" for x in geometry),
                               mesh_hits=sum(bool(int(x["inside_closed"]) or int(x["sphere_intersects"])) for x in geometry))
    gates["D"]["shared_prefix_proof"]=e32.load(args.work/"D-prefix-replay-proof.json")
    write_csv(args.report/"selector-hard-rerank.csv",ranks)
    write_csv(args.report/"trial-budget.csv",trials)
    write_csv(args.report/"new-geometry-paired.csv",pairs)
    write_csv(args.report/"failure-ledger.csv",ledger(trials,ranks,geometry))
    write_jsonl(args.report/"actual-lamps.jsonl",starts)
    write_jsonl(args.report/"optimizer-starts.jsonl",[s for s in starts if not s["oracle_diagnostic"]])
    writes = {"A":16,"B":12,"C":6,"D":24}
    write_json(args.report/"gates.json",gates)
    archives=package(args,trials,starts,configs)
    readme(args,gates,trials,configs)
    identity={}
    for r in trials:
        snapshot=e32.load(trial_origin(args,r)/"scene.json")
        identity[r["id"]]=dict(scene=snapshot["scene_hash"],camera=r["camera_sha256"],target=r["target_hash"],
              seed=r["seed"],prefix_64=r["prefix_64"],prefix_256=r["prefix_256"],prefix_512=r["prefix_512"],
              pool=r["pool_digest"],columns=r["dictionary_sha256"],initial=r["initial_hash"],final=r["final_hash"])
    write_json(args.report/"manifest.json",dict(schema="lightoptimization.e35c.v1",code_commit=getattr(args,"code_commit",None),
        preregistration=e32.load(args.work/"preregistration.json"),e34_reference=E34,frozen_l0_commit=e32.BASE,
        frozen_runtime=e32.provenance(args.project),source_sha256_lf=source_hashes(args),native_recovery_arms=writes,
        reused_native_controls=dict(A_exact=4,B_oracle=1,D_pairs=4),engine=e32.load(trial_origin(args,trials[0])/"scene.json"),
        new_scene_repeats=e32.load(args.work/"D-target-identities.json"),identities=identity,archives=archives,
        artifacts={p.name:e32.sha_file(p) for p in sorted(args.report.iterdir()) if p.is_file() and p.name!="manifest.json"}))
    print("E35-C packaged 58 new native recovery arms; 16 D pairs including E34",flush=True)

def readme(args,gates,trials,configs):
    a,b,c,d,e=(gates[k] for k in "ABCDE")
    winner=a["selected_for_natural"]
    best=next(r for r in a["methods"] if r["method"]==winner)
    totals=Counter()
    for row in trials:
        totals.update({k:row[k] for k in ("olat_images","hard_rerank_images","lm_images","total_images")})
    widest=d["combined"]
    rank={r["predictor"]:r for r in e if r["selector"]=="all_oracle_nontrivial"}
    lines=[
        "# E35-C · Support 选择、候选池规模与新几何",
        "",
        f"完成 58 个新原生恢复臂和 16 组跨场景配对，其中 4 组沿用 E34 Inside Stage。"
        f"物理成功要求所有灯一一匹配后分别满足位置误差 ≤5 cm、相对强度误差 ≤5%。"
        f"沿用冻结 E31 L0 `{e32.BASE[:7]}`，每个恢复臂 300 秒。"
        "统一使用 Unity 2022.3.62f3c1、URP 14.0.12、D3D11、448×256 线性 HDR 和固定白色 Point 灯。",
        "",
        "## A Room 七灯 Support 选择",
        "",
        "每个种子共 256 个候选，包含同一序列的 249 个均匀点与 7 个精确位置。"
        "按种子打乱 ID，再逐臂核对原生 OLAT SHA。精确位置与物理真值标记仅供离线计算召回。"
        "四个 E34 K7-A/B 精确位置与强度对照均通过。Oracle 恢复单列。",
        "",
        "| 选择器 | ≥6 个注入位置的种子数 | 物理通过 | 相对 S0 新通过 | 初值瓶颈中位数 cm |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in a["methods"]:
        lines.append(f"| {r['method']} | {r['at_least_6']}/4 | {r['successes']}/4 | {r['new_pass']} | {r['median_selected_cm']:.2f} |")
    lines.extend([
        "",
        f"{winner} 在同池同 L0 下新增 {best['new_pass']} 次恢复，支持将 Room 七灯的部分失败归因于 Support 选择。"
        f"该臂的注入召回为 {best['at_least_6']}/4 个种子达到至少 6/7，验收要求 3/4。"
        "S-B16 固定宽度 16，每次最多 8 个扩展。S-Swap 做两轮 one-out 和 two-out-with-refill。"
        "各臂作 bounded NNLS，候选通过完整 Signed-Log 抢占，最多 8 套完整灯阵进入原生 Hard 选择。",
        "",
        "[选择逐臂](selection-ablation.csv) · [逐灯召回与误差](k7-support-recall.csv)",
        "",
        "## B Complex 七灯池规模",
        "",
        "同种子的候选位置和原生 OLAT 列均逐列验证 U256 ⊂ U512 ⊂ U1024。"
        "选择统一用 S0。每盏灯到候选池的最近距离按 GT 顺序记录，独立于一对一的瓶颈配对。",
        "",
        "| 池规模 | 完整 60 cm 覆盖 | 保留完整覆盖的初值 | 物理通过 | Candidate 中位数 s |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for r in b["metrics"]:
        m=r["queries"]
        run=[x for x in trials if x["phase"]=="B-scale" and x["queries"]==m]
        retained=sum(x["pool_full_60"] and x["initial_bottleneck_position_cm"]<=60 for x in run)
        lines.append(f"| U{m} | {r['complete_60']}/4 | {retained}/4 | {r['successes']}/4 | {np.median([x['candidate_seconds'] for x in run]):.2f} |")
    lines.extend([
        "",
        f"沿用 E34 Complex 七灯 3301 的注入上界，物理通过为 {b['oracle_reference']['final_pass_physical']}。"
        "本轮扩大自然池的推广条件是完整覆盖与最终成功数同时提升。"
        f"通过门槛的扩池规模数为 {len(b['qualifying_sizes'])}。",
        "",
        "[逐种子、逐灯距离、初值和时间](k7-pool-scale.csv)",
        "",
        "## C 自然池复验",
        "",
        "| 自然池 | S0 物理通过 | 替代臂物理通过 | S0 丢失已有覆盖 | 替代臂丢失已有覆盖 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for p in c["pairs"]:
        lines.append(f"| {p['case']} / {p['seed']} | {p['S0_pass']} | {p['alt_pass']} | {p['S0_lost']} | {p['alt_lost']} |")
    lines.extend([
        "",
        f"自然池的 {winner} 新增 {c['paired_new_physical_successes']} 次恢复。"
        "两个有完整覆盖的自然池仍出现选中 Support 丢失覆盖。"
        "Inside Stage 首个预备抓取出现异常暗帧，正式配对重新预热并由两臂共享同一份原生暗帧和 256 列 OLAT。"
        "承担实际抓取的臂记录 256 张 OLAT 与 2 张暗帧，复用臂分别记录 0 张原生 OLAT 和 256 列复用，"
        "原生 Hard 复核与 L0 仍逐臂计费。默认选择器在本轮继续采用 S0。",
        "",
        "[自然池逐臂](natural-pool-selector.csv) · [验收及共享列 SHA](gates.json)",
        "",
        "## D 两套新原生几何与 Inside Stage",
        "",
        "Museum 和 Alchemist Demo 取自固定提交中的现成 .unity 文件，在已有 Light 工程下运行。"
        "依赖按场景引用导入。保留网格、变换与现有 Collider，运行时将外部材质映射为静态 URP Lit，"
        "关闭源场景灯光和 GI，用固定训练相机、独立留出相机以及 K2、K3 点灯重拍。"
        "新场景的 U64 是各自 G0/U256 的前 64 个位置和原生 OLAT 列。"
        "全部 4 个训练目标和 4 个留出目标的 Raw、Signed-Log 重拍损失均为 0。",
        f"独立抓取时有 {len(d['shared_prefix_proof'])} 组 Museum 前缀未通过逐位哈希，正式配对共享对应 U64 原生列，"
        "G0 补拍剩余 192 列。保留门槛使用包含 U64 抓取时间的 G0 保守单臂时间，原生图像账使用实际抓取次数。",
        "",
    ])
    for slug in ("e35-museum","e35-alchemist"):
        config=configs[slug]
        sample=next(x for x in trials if x.get("geometry")==slug)
        native=e32.load(trial_origin(args,sample)/"scene.json")
        source_asset=("Assets/" if slug=="e35-museum" else "ForgottenHouse/Assets/")+config["source_scene"]
        lines.append(f"- {slug} 的场景文件写有 {config['authored_lights']} 个 Light 组件，展开 Prefab 后共 "
                     f"{native['removed_lights']} 个，其中 {native['originally_enabled_lights']} 个启用。"
                     f"运行时适配了 {native['adapted_materials']} 种材质。 "
                     f"[源场景](https://github.com/{config['repository']}/blob/{config['revision']}/{source_asset})")
    lines.extend(["",
        "| 几何 | 配对数 | U64 通过 | G0 通过 | G0 胜/负/平 | 初值瓶颈中位数改善 | G0 最慢 Candidate s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for slug in ("e35-museum","e35-alchemist","inside-stage","combined"):
        row=d[slug]
        result="/".join(str(row["outcome"][key]) for key in ("win","loss","tie"))
        lines.append(f"| {slug} | {row['pairs']} | {row['passes']['U64']} | {row['passes']['G0']} | {result} | "
                     f"{row['median_relative_improvement']:.1%} | {row['G0_candidate_max_seconds']:.2f} |")
    audit=d["audit"]
    lines.extend([
        "",
        f"按物理成功数优先规则，合并样本的 G0 保留门槛{'通过' if widest['retain_G0'] else '未通过'}。"
        f"新场景审计覆盖 {audit['selected_positions']} 个选中位置与 {audit['final_positions']} 个末值位置，"
        f"记录 {audit['collider_illegal']} 个 Collider 非法点与 {audit['mesh_hits']} 条三角面重叠或封闭网格内点。"
        "选中几何在优化后独立审计，原生候选约束仍采用既有的 Collider 球测。",
        "",
        "[16 组配对含 Raw/Log/Display 留出指标](new-geometry-paired.csv) · "
        "[选中与末值三角面检查](d-geometry-acquired.csv) · [源资产 SHA](scene-source-lock.json)",
        "",
        "## E Signed-Log 与原生 Hard",
        "",
        "| 代理 | 与原生 Hard top-1 同 ID | 排序翻转 / 可比较对 | 原生 Hard 图 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for label, key in (("Signed-Log","log_proxy_F"),("Raw","raw_proxy_F")):
        r=rank[key]
        lines.append(f"| {label} | {r['exact_top1']}/{r['trials']} | {r['inversions']}/{r['comparable_pairs']} | {r['hard_images']} |")
    lines.extend([
        "",
        "排名表使用 A 中每个有两个及以上复核项的选择臂。Raw 负对照只给同一组已渲染候选重排，"
        "表中每个代理引用同一批 Hard 图。候选最终排序取真实完整灯阵的原生 Hard。",
        f"全矩阵实际记录 {totals['olat_images']:,} 张 OLAT、{totals['hard_rerank_images']:,} 张候选 Hard 复核、"
        f"{totals['lm_images']:,} 张 L0 评估和 {totals['total_images']:,} 张原生图。全图数还含预热和初始化。"
        "留出复拍单独记账。",
        "",
        "[每臂复核排名](selector-hard-rerank.csv) · [细分预算](trial-budget.csv) · [归因记录](failure-ledger.csv)",
        "",
        "## 复现与交接",
        "",
        "在仓库已有 Light 工程下运行。先将 Museum 固定提交的 codeload ZIP 放到 "
        f"`results/e35c/sources/museum-{scene.MUSEUM}.zip`，"
        "将 TheForgottenHouse 的固定提交稀疏签出到 `results/e35c/sources/alchemist-source`，"
        f"只检出 `ForgottenHouse/Assets/BK_AlchemistHouse`（`{scene.ALCHEMIST}`）。依赖目录和 SHA 可从源锁核验。",
        "",
        "~~~powershell",
        "python mvp/blackbox_e35c.py all --unity <Unity.exe> --spec <E35-C_candidate_next_experiments.md>",
        "~~~",
        "",
        "第三方原始资产由对应上游取得。对于优化线，可用盲包中的训练 RGB、候选灯阵和 `l0-replay.json`"
        "复播冻结 L0。JSONL 分别保存候选端交付时的 float32 坐标与强度，以及冻结 L0 归一化后首次原生帧的坐标、"
        "强度和目标值，两种状态各有哈希。新场景 GT 和留出 RGB 在独立评估包。",
        "",
        "[完整灯阵 JSONL](actual-lamps.jsonl) · [优化盲包](optimizer-blind-handoff.zip) · "
        "[独立评估包](new-geometry-evaluator.zip) · [原生回执](native-evidence.zip) · [参数与哈希](manifest.json)",
        "",
    ])
    (args.report/"README.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")
