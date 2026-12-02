"""Finalize E34-C's failure evidence, native held-out metrics, and handoff archives."""

from collections import defaultdict
import itertools
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw

import blackbox_e32c as e32
from blackbox_e32c_metrics import rig_hash
from blackbox_e32c_report import display, fidelity, pixels, write_csv
from blackbox_e33c_report import write_json, zip_files
import blackbox_e34c as plan
from blackbox_e34c_experiments import phase_c
from blackbox_e34c_scene import CASES, HELD_STAGE, SEEDS, TRAIN_STAGE, external_task, phase_d


def paired_held(args, trials, starts, config):
    drops = {}
    for s in starts:
        if rig_hash(s["rig_native_parameters"]) != s["initial_hash"] or rig_hash(s["final"]) != s["final_hash"]:
            raise ValueError(f"E34 selected rig state changed: {s['id']}")
        for stage, lamps in (("initial", s["rig_native_parameters"]), ("final", s["final"])):
            k = len(lamps)
            name = f"{s['id']}-{stage}"
            drops[name] = external_task(config, name, s["case_id"], k, (0, 1, 2), rig=lamps)
    local = args.work / "evaluator"
    out = e32.call(args, local, "D-solution-retakes", "capture", list(drops.values()))
    identities = e32.load(args.work / "D-target-identities.json")
    for r in trials:
        case = r["case"]
        tag = identities[case]
        target = np.concatenate((pixels(local / TRAIN_STAGE / case / "pixels.rgb", tag["target_sha256"]),
                                 pixels(local / HELD_STAGE / case / "pixels.rgb", tag["held_sha256"])))
        for stage in ("initial", "final"):
            p = out / f"{r['id']}-{stage}"
            shot = e32.load(p / "render.json")
            camera = e32.load(p / "scene.json")["camera_ids"]
            if camera != tag["train_cameras"] + tag["held_cameras"]:
                raise ValueError(f"Held-out matrices differ in {p.name}")
            vals = fidelity(target, pixels(p / "pixels.rgb", shot["target_hash"]), r["p90"])
            delta = abs(float(vals["log"][0] ** 2) - r[f"{stage}_Hard_F"])
            if delta > 2e-6:
                raise ValueError(f"Native HDR retake disagreed with training loss in {p.name}")
            for mapping, view_values in vals.items():
                r[f"{stage}_held_{mapping}_NRMSE"] = float(np.sqrt(np.mean(view_values[1:] ** 2)))
                for i, value in enumerate(view_values[1:], 1):
                    r[f"{stage}_v{i}_{mapping}_NRMSE"] = float(value)
            r[f"{stage}_retake_images_evaluator"] = shot["cameras"]
            r[f"{stage}_retake_rgb_sha256"] = shot["target_hash"]
        r["held_target_sha256"] = tag["held_sha256"]
    return out


def pairs(trials):
    lookup = {(r["case"], r["seed"], r["method"]): r for r in trials}
    table = []
    for case, seed in itertools.product(CASES, SEEDS):
        a, b = (lookup[case, seed, method] for method in ("U64", "G0"))
        if any(a[key] != b[key] for key in ("target_hash", "scene_hash", "camera_sha256", "held_target_sha256")):
            raise ValueError(f"Unmatched new scene pair: {case}/{seed}")
        row = {k: a[k] for k in ("case", "seed", "k", "target_hash", "scene_hash", "camera_sha256", "held_target_sha256")}
        metrics = ["initial_bottleneck_position_cm", "initial_max_relative_intensity", "initial_Raw_NRMSE", "initial_Log_NRMSE",
                   "initial_Display_NRMSE", "final_pass_physical", "final_Hard_F", "final_Hungarian_max_position_cm", "final_max_relative_intensity",
                   "final_held_log_NRMSE", "final_held_raw_NRMSE", "final_held_display_NRMSE", "candidate_seconds", "lm_seconds", "total_seconds", "total_images",
                   *(f"pool_{metric}_{r}" for r in (20, 30, 60) for metric in ("recall", "match", "full"))]
        for m, metrics_source in (("U64", a), ("G0", b)):
            row.update({m + "_" + key: metrics_source[key] for key in metrics})
        one, two = a["final_pass_physical"], b["final_pass_physical"]
        row.update(new_pass=int(two > one), new_fail=int(one > two))
        table.append(row)
    return table


def decide(policy, comparison):
    a, b = (sum(x[m + "_final_pass_physical"] for x in comparison) for m in ("U64", "G0"))
    initial = {m: float(np.median([x[m + "_initial_bottleneck_position_cm"] for x in comparison])) for m in ("U64", "G0")}
    change = (initial["U64"] - initial["G0"]) / max(initial["U64"], 1e-9)
    losses = sum(x["new_fail"] for x in comparison); gains = sum(x["new_pass"] for x in comparison)
    max_time = max(x["G0_candidate_seconds"] for x in comparison)
    tied = policy["tied_gate"]
    tied_pass = b == a and losses == 0 and change >= tied["median_initial_bottleneck_relative_improvement_at_least"] and max_time <= tied["maximum_candidate_seconds"]
    return dict(U64=a, G0=b, pairs=len(comparison), paired_new_pass=gains, paired_new_fail=losses,
                initial_bottleneck_median_cm=initial, relative_improvement=change, G0_candidate_max_seconds=max_time,
                keep_G0_for_this_geometry=bool(b > a or tied_pass), rule=policy)


def failures(c, d, B):
    fixture_baseline = {r["case"]: float(r["raw_l2_rel"]) for r in B if r["fixture"] == "nested-GT" and r["k"] == "7" and
                        r["predictor"] == "matched" and r["shadow"] == "Hard"}
    out = []
    for t in itertools.chain(c, d):
        if t["final_pass_physical"]:
            continue
        cause = []
        if not t["pool_full_60"]:
            cause.append("pool_not_full_at_60cm")
        if t["pool_full_60"] and t["initial_bottleneck_position_cm"] > 60:
            cause.append("selected_set_lost_available_60cm_coverage")
        if t["method"] == "K7-C" and t["injected_selected_count"] < 7:
            cause.append("S0_skipped_available_exact_GT_positions")
        if t["initial_max_relative_intensity"] > .05:
            cause.append("initial_intensity_error_under_position_matching")
        if t.get("nnls_converged") == "False":
            cause.append("NNLS_iteration_limit")
        cause.append("frozen_L0_final_physical_gate_unmet")
        out.append(dict(id=t["id"], case=t["case"], method=t["method"], source=t["source"], evidence=";".join(cause),
            pool_full_60=t["pool_full_60"], pool_match_60=t["pool_match_60"], pool_full_100=t["pool_full_100"],
            pool_bottleneck_cm=t["pool_bottleneck_cm"], selected_bottleneck_cm=t["initial_bottleneck_position_cm"],
            initial_max_relative_intensity=t["initial_max_relative_intensity"], nnls_converged=t.get("nnls_converged", "NA"),
            nnls_kkt=t.get("nnls_kkt", "NA"), lower_hits=t.get("lower_hits", "NA"), upper_hits=t.get("upper_hits", "NA"),
            injected_selected=t.get("injected_selected_count", "NA"), hard_matched_GT_OLAT_relative_L2=fixture_baseline.get(t["case"], "NA"),
            mapped_selection_proxy_F=t.get("proxy_mapped_F", "NA"), initial_native_Hard_F=t["initial_Hard_F"], final_native_Hard_F=t["final_Hard_F"],
            final_bottleneck_cm=t["final_bottleneck_position_cm"], stop=t["stop"], total_images=t["total_images"], total_seconds=t["total_seconds"]))
    return out


def held_preview(args, retakes, trials):
    w, h = 220, 126
    dest = Image.new("RGB", (6*w+16, 2*(h+26)+37), "#eef1f3")
    pen = ImageDraw.Draw(dest)
    headers = ("Target v0", "U64 final v0", "U256 final v0", "Target held v1", "U64 held v1", "U256 held v1")
    for col, name in enumerate(headers):
        pen.text((8+col*w, 8), name, fill="#152c3d")
    for i, case in enumerate(CASES):
        u, g = (next(t for t in trials if t["case"] == case and t["seed"] == SEEDS[0] and t["method"] == m) for m in ("U64", "G0"))
        a, b = [pixels(retakes / (t["id"]+"-final") / "pixels.rgb") for t in (u, g)]
        t = pixels(args.work / "evaluator" / TRAIN_STAGE / case / "pixels.rgb")[0]
        held = pixels(args.work / "evaluator" / HELD_STAGE / case / "pixels.rgb")[0]
        y = 27 + i*(h+26)
        for j, raw in enumerate((t, a[0], b[0], held, a[1], b[1])):
            frame = Image.fromarray((np.clip(display(raw[::-1]), 0, 1)*255).round().astype("uint8"))
            dest.paste(frame.resize((w-5, h), Image.Resampling.LANCZOS), (8+j*w, y))
        pen.text((8,y+h+4), f"{case}  {SEEDS[0]}   U64 {'PASS' if u['final_pass_physical'] else 'FAIL'}   U256 {'PASS' if g['final_pass_physical'] else 'FAIL'}", fill="#152c3d")
    dest.save(args.report / "new-scene-native.png", optimize=True)


def package(args, config, B, c, d, d_starts):
    out, work = args.report, args.work
    raw = work / "evaluator"
    payload = {f"targets/{name}.rgb": work / "blind/targets" / f"{name}.rgb" for name in CASES}
    replay = [external_task(config, s["id"], s["case_id"], s["k"], method="lm-only", rig=s["rig_native_parameters"], target_hash=s["target_hash"], seed=s["seed"]) for s in d_starts]
    write_json(work / "replay.json", dict(role="run", tasks=replay))
    payload.update({"candidate-starts.jsonl":out/"new-scene-initial-rigs.jsonl", "l0-replay.json":work/"replay.json", "scene-source-lock.json":out/"scene-source-lock.json"})
    d_ids = e32.load(work / "D-target-identities.json")
    write_json(work / "blind-manifest.json", dict(schema="lightoptimization.e34c-handoff.v1", e31_l0=e32.BASE, targets=d_ids,
        fitted_case_count=len(d_starts), members_sha256={k:e32.sha_file(p) for k,p in payload.items()}))
    payload["manifest.json"] = work / "blind-manifest.json"
    zip_files(out / "new-scene-blind-inputs.zip", payload)
    truth = {"D-frozen-gt.json":raw/"D-frozen-gt.json"}
    for case in CASES:
        truth.update({f"{case}/held/{name}":raw/HELD_STAGE/case/name for name in ("pixels.rgb","render.json","scene.json")})
    write_json(work / "offline-manifest.json", dict(blind_manifest_sha256=e32.sha_file(work / "blind-manifest.json"), members_sha256={k:e32.sha_file(p) for k,p in truth.items()}))
    truth["manifest.json"] = work / "offline-manifest.json"
    zip_files(out / "new-scene-offline-evaluator.zip", truth)
    evidence = {}
    for row in c + d:
        if row["source"] != "E34-C":
            continue
        if row in c:
            directory = raw / "oracle" / ("C-exact" if row["method"] == "K7-A" else "C-oracle")
        else:
            directory = work / "blind/D-new-geometry"
        origin = directory / row["id"]
        for name in ("scores.csv", "draws.csv", "scene.json", "result.json", "online-pool.csv", "selection-audit.csv", "selected.csv", "oracle-nnls.csv"):
            if (origin / name).is_file(): evidence[f"{row['id']}/{name}"] = origin / name
    worst = max(B, key=lambda r:float(r["raw_l2_rel"]))["id"]
    evidence.update({f"{worst}/{name}":raw/"B-additivity"/worst/name for name in ("frames.f32", "frames.csv", "scene.json")})
    evidence["B-fixed-fixtures.json"] = work / "B-fixed-fixtures.json"
    zip_files(out / "native-evidence.zip", evidence)


def write_readme(args, c, d, comparison, config, B, gates):
    out = args.report
    group = {(r["scene"],r["group"]):r for r in e32.table(out / "mesh-summary.csv")}
    a = group["complex", "pool"]; b = group["complex", "selected"]; m = group["complex", "gt"]
    stage = e32.load(args.work / "D-geometry-control.json")
    rank = e32.table(out / "olat-ranking.csv")
    r0, r_raw = (next(r for r in rank if r["case"] == "complex-near3" and r["predictor"] == "scaled_olat" and r["proxy_space"] == space)
                 for space in ("log", "raw"))
    maxb = max((r for r in B if r["shadow"] == "Hard" and r["predictor"] == "matched"), key=lambda x:float(x["raw_l2_rel"]))
    chosen = gates["D_unseen_geometry"]
    lines = ["# E34-C · 候选几何、OLAT 一致性和七灯诊断", "",
             f"沿用 E33-C `{plan.BASE[:7]}`、E32-O `{plan.OPT[:7]}` 与冻结 E31 L0 `{e32.BASE[:7]}`。原生 Unity 448×256 线性 HDR、Forward+、Hard、白色 Point，强度范围 0.055–9，Range 9 m。每个恢复臂上限 300 秒，成功要求每盏灯一对一匹配满足 5 cm 和 5%。 [冻结配置与哈希](manifest.json)", "",
             "## A Mesh 与 Collider 审计", "",
             f"Complex 的 {a['positions']} 条池点记录中，有 {a['hit_non_direct']} 条与缺少直接 Collider 的真实三角网格冲突，其中 {a['hit_strict_missing']} 条命中无层级 Collider 且无 AABB 重叠的网格。"
             f"{b['positions']} 个初始选中灯位、{m['positions']} 个 GT 灯位上的对应冲突为 {b['hit_non_direct']} 与 {m['hit_non_direct']}。记录按试次保留，同一位置可出现在多个试次。MeshFree 配对门槛未触发。",
             "以 AABB 限制候选面搜索，再计算三角面最短距离和 6 cm 球交。封闭且定向一致的网格另外计算立体角内点。开口网格保留表面交叉。 [逐点审计](mesh-candidate-overlap.csv) · [渲染几何](mesh-renderers.csv) · [类别计数](mesh-summary.csv)", "",
             "## B 原生 OLAT 叠加", "",
             f"完成 {gates['B_additivity']['fixtures']} 套固定灯阵、{gates['B_additivity']['actual_cameras']} 张原生图。等强度单灯叠加的最大 Hard 相对 L2 为 {float(maxb['raw_l2_rel']):.2%}（`{maxb['id']}`），所有 Off 对照的最大误差为 {gates['B_additivity']['max_off']:.2g}。结果支持把偏差归类为 Hard 可见性或阴影相关交互。",
             f"Complex-near3 的六套盲选组合中，标称强度 2 的线性 OLAT 预测相对原生多灯 Hard Signed Log 排名，代理用 Signed Log 时翻转 {r0['pair_inversions']}/{r0['comparable_pairs']}，用 Raw 时翻转 {r_raw['pair_inversions']}/{r_raw['comparable_pairs']}。对照只覆盖这些已测组合。",
             f"最大偏差样本中，{float(maxb['high_response_pixel_fraction']):.1%} 的高响应像素贡献 {float(maxb['high_response_error_energy']):.1%} 的误差能量，阴影梯度代理区贡献 {float(maxb['shadow_boundary_proxy_error_energy']):.1%}。阴影梯度来自 Hard−Off 图像的空间差分。",
             "", "| 固定 GT 前缀 | K1 Hard | K2 Hard | K3 Hard | K7 Hard | K7 Off |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for case in plan.SEVEN:
        def item(mode,k): return float(next(r["raw_l2_rel"] for r in B if r["case"] == case and int(r["k"]) == k and r["shadow"] == mode and r["predictor"] == "matched"))
        lines.append(f"| {case} | " + " | ".join(f"{item('Hard',k):.3g}" for k in (1,2,3,7)) + f" | {item('Off',7):.3g} |")
    lines += ["", "[Raw/Log/Display 与像素分位](olat-additivity.csv) · [排序对照](olat-ranking.csv) · [抓图与图集回执](olat-native-frames.csv)", "",
              "## C 七灯 Oracle", "", "| 试次 | 实际查询 | 选中注入灯数 | 初始 Hard F | 末值瓶颈 cm | 物理通过 | 原生图数 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in c:
        if r["source"] == "E34-C":
            lines.append(f"| {r['id']} | {r['queries']} | {r.get('injected_selected_count', '—') if r['method']=='K7-C' else '—'} | {r['initial_Hard_F']:.4g} | {r['final_bottleneck_position_cm']:.2f} | {r['final_pass_physical']} | {r['total_images']} |")
    room = [r for r in c if r["case"] == plan.SEVEN[0] and r["method"] == "K7-C"]
    lines += ["", f"K7-A 与 K7-B 在两套场景都通过。Room 的两个 K7-C 完整池均含 7 个精确位置，S0 分别选中 {'、'.join(str(r['injected_selected_count']) for r in room)} 个，二者均未恢复。Complex 的两个 K7-C 各选满七个注入点并恢复，原始 G0 均未通过，60 cm 池匹配为 6 与 5。",
              "原始 E33 U64/G0 八条作为同输入历史对照。每个位置与每盏灯强度、首次 LM 姿态、选中 ID、NNLS 状态和边界记录在回执中。 [Oracle 阶梯](k7-oracle-ladder.csv) · [实际初值](k7-initial-rigs.jsonl) · [失败证据](failure-ledger.csv)", "",
              "## D 新几何配对", "",
              f"使用发布者原生 `Scn_InsideMood.unity`，固定于 `{config['source_commit'][:7]}`。源场景有 {stage['removed_lights']} 个 Light 组件，其中 {stage['originally_enabled_lights']} 个启用。沿用原 Main Camera，另固定两台独立留出视角。可见网格与 Collider 在候选采样前完成审计，GT 的五个灯位均通过。 [原始场景与许可](https://github.com/freesleeperr/inside-stage-unity/tree/{config['source_commit']}/Samples~/InsideStageDemo) · [资产锁定](scene-source-lock.json) · [预审](new-scene-mesh-preflight.csv)", "",
              "留出预审发现原湿地材质随时间改变。正式捕获在内存中固定波纹速率为零，训练和留出统一重新捕获并通过 1e-12 重拍门槛。 [复拍修订](capture-amendment.json)", "",
              "| GT / 种子 | U64 物理通过 | G0 物理通过 | U64 / G0 初值瓶颈 cm | U64 / G0 留出 Log NRMSE | U64 / G0 原生图 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in comparison:
        lines.append(f"| {r['case']} / {r['seed']} | {r['U64_final_pass_physical']} | {r['G0_final_pass_physical']} | {r['U64_initial_bottleneck_position_cm']:.1f} / {r['G0_initial_bottleneck_position_cm']:.1f} | {r['U64_final_held_log_NRMSE']:.4g} / {r['G0_final_held_log_NRMSE']:.4g} | {r['U64_total_images']} / {r['G0_total_images']} |")
    lines += ["", f"G0 与 U64 在该场景的结果为 {chosen['G0']}/4 与 {chosen['U64']}/4。对照仅包含两个 GT，每个 GT 使用两种候选随机种子。"
              f"按登记规则，这个场景{'达到 G0 保留门槛' if chosen['keep_G0_for_this_geometry'] else '优先保留 U64 参考'}。 [配对及 20/30/60 cm 覆盖](new-scene-paired.csv) · [逐臂时延和误差](new-scene-trials.csv) · [训练与留出图](new-scene-native.png)", "",
              "E 的条件是应用侧具备可靠漫游参考。本轮只取得受控留出，因此保留了单视角主矩阵。 [条件回执](gates.json)", "",
              "## 复现与交接", "", "使用仓库已有 `Light/` 工程和 Unity 2022.3.62f3c1。随报告提供的 MIT 静态资产会自动导入。", "",
              "```powershell", "python mvp/blackbox_e34c.py all --unity <Unity.exe> --spec <E34-C_candidate_diagnostic_requirements.md>", "```", "",
              "[原生回执与最强偏差样本的帧](native-evidence.zip) · [新场景盲包](new-scene-blind-inputs.zip) · [独立评估包](new-scene-offline-evaluator.zip) · [静态场景资产](inside-stage-native.zip)", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def finish(args, c, d, d_starts, config):
    out = args.report
    held = paired_held(args, d, d_starts, config)
    B = e32.table(out / "olat-additivity.csv")
    table = pairs(d)
    policy = e32.load(args.work / "D-analysis-policy.json")
    gates = dict(A_mesh=e32.load(args.work / "A-gate.json"), B_additivity=e32.load(args.work / "B-gate.json"),
                 C_exact=e32.load(args.work / "C-controls.json")["exact_pass"], D_unseen_geometry=decide(policy, table),
                 E_multiview=dict(triggered=False, reason=policy["application_multiview"]))
    write_csv(out / "failure-ledger.csv", failures(c, d, B))
    write_csv(out / "new-scene-trials.csv", d)
    write_csv(out / "new-scene-paired.csv", table)
    write_json(out / "gates.json", gates)
    shutil.copyfile(args.work / "D-capture-amendment.json", out / "capture-amendment.json")
    held_preview(args, held, d)
    package(args, config, B, c, d, d_starts)
    write_readme(args, c, d, table, config, B, gates)
    prereg = e32.load(args.work / "preregistration.json")
    sha = lambda p: e32.sha(p.read_bytes().replace(b"\r\n", b"\n"))
    native = args.project / "Assets/LightingMvp/Editor"
    scripts = sorted(native.glob("E34Candidate*.cs")) + [native / n for n in ("E32CandidateExperiment.cs", "E32CandidateLm.cs", "E33CandidateExperiment.cs")]
    sources = {p.name:sha(p) for p in scripts + sorted((plan.ROOT/"mvp").glob("blackbox_e34c*.py"))}
    metadata = dict(preregistration=prereg, source_sha256_lf=sources,
        pipeline=e32.provenance(args.project), scene_source=config, new_target_identities=e32.load(args.work / "D-target-identities.json"),
        historical_native_trials_reused=8, new_oracle_trials=sum(r["source"] == "E34-C" for r in c), new_scene_trials=len(d),
        artifacts={p.name:e32.sha_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    write_json(out / "manifest.json", metadata)
    print(f"E34-C complete: {metadata['new_oracle_trials']} oracle and {metadata['new_scene_trials']} unseen-scene recovery arms", flush=True)


def continue_experiment(args, hist):
    if args.phase == "diagnose":
        phase_c(args, hist)
        return
    policy = dict(primary="number of complete physical successes, paired with U64",
                  tied_gate=dict(no_paired_losses=True, median_initial_bottleneck_relative_improvement_at_least=.20, maximum_candidate_seconds=60),
                  scope="engineering rule on one new scene only",
                  application_multiview="no matched application roaming input specified; synthetic held views reserved for evaluation")
    e32.dump(args.work / "D-analysis-policy.json", policy)
    c, c_starts, passed = phase_c(args, hist)
    if not passed:
        raise ValueError("Frozen seven-light exact control failed and needs optimization-side diagnosis")
    d, d_starts, config = phase_d(args)
    if args.phase != "new-scene":
        finish(args, c, d, d_starts, config)
