"""Export and verify native E31 receipts, checkpoint journals, aliases and unmet arms."""

import argparse
import collections
import csv
import hashlib
import json
import math
import shutil
import statistics
import zipfile
from pathlib import Path

import numpy as np

from blackbox_e24 import ROOT
from blackbox_e26 import dump, read, rows
from blackbox_e29 import sha
from blackbox_e29_report import decode_target, zip_sources
from blackbox_e31 import E30, E30Evidence, lock_plan
from blackbox_e31_plan import BASE, IMAGE_MARKS, SPOT, TIME_MARKS, ident


DIAGNOSTICS = {"A-fixed", "A-fixed-snapshots", "B-fixed", "C-local-audit", "G1-coordinate", "G1-fixed-work", "G1-B2-numeric",
               "U5-branch-audit", "U8-parity"}
GAPS = {
    "R": ("U1-replay",), "A": ("A-fixed", "A-fixed-snapshots", "A-dynamic", "A-snapshot", "A-fresh-hot", "A-fresh-cold", "A-order"),
    "B": ("B-fixed", "B-online", "B-independent", "B-combined"), "C": ("C-local-audit", "C-branch", "C-ladder", "C-joint"),
    "D": ("D-envelope", "D-confirm", "D-point", "U5-online", "U5-branches", "U5-branch-audit", "U5-cost-restart"),
    "E": ("U6-cache", "U6-positive"), "F": ("U7-visual", "A-snapshot"),
    "G": ("G1-coordinate", "G1-timing", "G1-fixed-work", "G1-B2-numeric", "U8-parity", "U8-timing", "G2-switch", "G2-method"),
    "A-dynamic": ("A-dynamic",), "B-damping": ("B-fixed", "B-online", "B-independent"),
    "B-combined": ("B-combined",), "C-independent-cma": ("C-independent-cma",),
    "E-online": ("U6-cache", "U6-positive"), "G1-gram-gpu": ("U8-parity", "U8-timing"),
}


def table(path, items, columns=()):
    data = list(items)
    columns = list(dict.fromkeys([*columns, *(k for r in data for k in r)]))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: json.dumps(v, separators=(",", ":"), ensure_ascii=False) if isinstance(v, (dict, list)) else v
                          for k, v in r.items()} for r in data)


def at(directory, filename):
    p = directory / filename
    return rows(p) if p.is_file() else []


def gather(root, ids, filenames):
    for key in ids:
        for filename in filenames:
            for r in at(root / key, filename):
                yield dict(r, evidence_file=filename) if len(filenames) > 1 else r


def native_check(arm, result, candidates, queries):
    errors = []
    cap, clock = arm["cap"], arm["e31Seconds"]
    online, prefix = result["cameras"], result.get("e31PrefixImages", 0)
    if not 0 <= online <= cap:
        errors.append(f"camera cap {online}/{cap}")
    if arm.get("e31CumulativeCap") and prefix + online > arm["e31CumulativeCap"]:
        errors.append("shared-prefix camera count exceeds the cumulative hard cap")
    if arm["stage"] in DIAGNOSTICS:
        return [*errors, "fixed audit cost or classification"] if online or not result.get("auditCameras") else errors
    if not candidates or not queries:
        return [*errors, "missing complete optimization journals"]
    count, late = 0, []
    for row in queries:
        count += int(row["query_images"])
        if count != int(row["total_images"]) or prefix + count != int(row["cumulative_images"]):
            errors.append(f"query camera reconciliation at {count}")
            break
        t0, t1 = float(row["start_s"]), float(row["completed_s"])
        if t1 < t0 or (clock and t0 >= clock):
            errors.append(f"invalid dispatch at {count} ({t0:.6f}, {t1:.6f})")
        if clock and t1 > clock:
            late.append(count)
    if count != online:
        errors.append(f"query total {count}, native {online}")
    if len(late) > 1 or (late and late[-1] != online):
        errors.append("more than one in-flight query beyond deadline")
    actual = result.get("optimizationSeconds", 0) + result.get("e31PrefixSeconds", 0)
    if clock and actual > clock + result.get("e31OverrunSeconds", 0) + .05:
        errors.append(f"unexplained overrun at {actual:.4f}s")
    if clock and result.get("stop") == "safety_image_ceiling" and online < cap - 1500:
        errors.append("reported safety ceiling prematurely")
    eligible = []
    for row in candidates:
        expected = not clock or float(row["completed_s"]) <= clock
        if (row["eligible"] == "1") != expected:
            errors.append(f"candidate eligibility at {row['images']}")
        if expected and row["legal"] == "1":
            eligible.append(row)
    if not eligible:
        errors.append("no budget-eligible legal full-F candidate")
    else:
        winner = min(eligible, key=lambda r: float(r["f"]))
        if not math.isclose(float(winner["f"]), result["loss"], rel_tol=2e-13, abs_tol=1e-15):
            errors.append("final loss differs from ledger minimum")
        if [float(t) for t in winner["theta"].split(";")] != result.get("final"):
            errors.append("final physical pose differs from the scored incumbent")
    return errors


def structure_check(a, r, path):
    stage = a["stage"]
    errors = []
    if a["policy"] == "e29-cma":
        handoff = cma_handoff(path, r)
        if len(handoff) != 1 or int(handoff[0]["cma_allocated"]) != 1890 or int(handoff[0]["cma_cameras"]) != 1890:
            errors.append("missing frozen 1,890-image CMA handoff")
    if stage == "B-fixed":
        actual = [row["mode"] for row in at(path, "damping-audit.csv")]
        if actual != ["LampScaled", "Covariant", "Decoupled"]:
            errors.append("three native proposals do not share the fixed model")
    if stage == "A-dynamic" and not at(path, "dynamic-chart.csv"):
        errors.append("dynamic chart never surveyed a full native model")
    if stage == "U8-parity" and len(at(path, "gpu-gram-parity.csv")) != 1:
        errors.append("missing fixed-input GPU Gram comparison")
    if stage in ("C-branch", "U5-branches") or (stage == "C-off-view" and a["policy"] == "e31-view-branches"):
        branch = at(path, "e31-view-branches.csv")
        if len(branch) != (1 if a.get("e31ViewMask") else 3):
            errors.append("missing registered single/pair/full branch")
    if stage in ("A-fresh-hot", "G2-method", "U1-replay") and a.get("e30SameProcessResume"):
        if not (path / "checkpoint-v2.state").is_file() or len(at(path, "checkpoint_after.csv")) != 1:
            errors.append("no same-process checkpoint and fixed-pose replay evidence")
    if stage == "G2-switch":
        start = "switch-before.state" if a.get("e31ControllerCheckpoint") == "continuous" else "checkpoint-v2.state"
        if not (path / start).is_file() or not (path / "switch-after.state").is_file():
            errors.append("missing controller state before or after switching")
    if stage == "U7-visual" and r["models"] != 2:
        errors.append("fixed visual refinement did not finish two models")
    return errors


def cma_handoff(path, result):
    recorded = at(path, "cma-handoff.csv")
    if recorded or result.get("stop") != "wall_clock":
        return recorded
    generations = at(path, "cma-trials.csv")
    captures = at(path, "budget-queries.csv")
    scored = [r for r in at(path, "budget-candidates.csv")
              if r["segment"] == "cma" and r["eligible"] == r["legal"] == "1"]
    last = [r for r in captures if r["segment"] == "cma"]
    lm = [r for r in captures if r["segment"] == "cma_refine"]
    if not (generations and scored and last and lm and last[-1]["total_images"] == generations[-1]["cameras"] == "1890" and
            lm[0]["phase"] == "initial" and int(lm[0]["total_images"]) == 1890 + int(lm[0]["query_images"])):
        return []
    best = min(scored, key=lambda r: float(r["f"]))
    if not any(r["segment"] == "cma_refine" and r["images"] == lm[0]["total_images"] and
               r["theta"] == best["theta"] for r in at(path, "budget-candidates.csv")):
        return []
    return [dict(arm=result["id"], prefix_cameras=0, prefix_stop="none", prefix_kind="none",
                 cma_cameras=1890, cma_allocated=1890, generations=len(generations),
                 incomplete_generations=sum(r["complete"] == "0" for r in generations),
                 handoff_f=best["f"], handoff_theta=best["theta"], handoff_seconds=last[-1]["completed_s"],
                 lm_cameras=result["cameras"]-1890, lm_f=result["loss"], stop=result["stop"],
                 evidence_file="cma-trials.csv + budget-queries.csv + budget-candidates.csv")]


def text_digest_matches(path, expected):
    data = path.read_bytes()
    lf = data.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(v).hexdigest() == expected for v in (data, lf, lf.replace(b"\n", b"\r\n")))


def budget_rows(a, r, candidates):
    pimg, ptime = r.get("e31PrefixImages", 0), r.get("e31PrefixSeconds", 0)
    elapsed = r["optimizationSeconds"] + ptime
    images = pimg + r["cameras"]
    base = dict(id=a["id"], case=a["case"], stage=a["stage"], prefix_images=pimg, prefix_seconds=ptime,
                prefix_mode="hot_resume" if a.get("e30SameProcessResume") else "cold_restart" if pimg else "original",
                total_images=images, online_images=r["cameras"], elapsed_s=elapsed, increment_s=r["optimizationSeconds"],
                cap_images=a["cap"], cap_seconds=a["e31Seconds"], overrun_s=r.get("e31OverrunSeconds", 0),
                complete_models=r["models"] + r.get("e31PrefixModels", 0), incremental_models=r["models"],
                survey_models=r.get("e31SurveyModels", 0),
                last_phase=r.get("e31LastCompletedPhase", ""), stop=r["stop"])
    legal = [q for q in candidates if q["legal"] == q["eligible"] == "1"]
    for kind, marks, key, last in (("images", (*IMAGE_MARKS, 8376) if pimg else IMAGE_MARKS, "cumulative_images", images),
                                   ("seconds", TIME_MARKS, "completed_s", elapsed)):
        if kind == "seconds" and not a["e31Seconds"]:
            continue
        for mark in sorted(marks):
            eligible = [q for q in legal if float(q[key]) <= mark]
            incumbent = min(eligible, key=lambda q: float(q["f"])) if eligible and mark <= last else None
            fields = {f"incumbent_{k}": v for k, v in incumbent.items() if k not in ("arm", "incumbent")} if incumbent else {}
            yield dict(base, kind=kind, mark=mark, state="measured" if incumbent else
                       "unreached" if mark > last else "before_recorded_prefix", **fields)
    yield dict(base, kind="terminal", mark="", state="measured", incumbent_f=r["loss"], incumbent_pass=r["pass"],
               incumbent_max_cm=r["maxCm"], incumbent_max_intensity=r["maxRelative"], incumbent_max_color=r["maxColor"],
               incumbent_theta=r["final"])


def paired(control, variant, lookup, name):
    if control not in lookup or variant not in lookup:
        return None
    a, b = lookup[control], lookup[variant]
    if a.get("status") != "completed" or b.get("status") != "completed":
        return None
    keys = ("loss", "maxCm", "maxRelative", "maxColor", "pass", "cameras", "auditCameras", "models", "optimizationSeconds",
            "firstIncumbentCamera", "firstIncumbentSeconds", "heldLog", "heldRaw", "heldDisplay")
    return dict(group=name, control=control, variant=variant, target_match=a.get("targetSha256") == b.get("targetSha256"),
                initial_match=a.get("initial") == b.get("initial"), cap_match=a.get("cap") == b.get("cap"),
                lost_success=a.get("pass") is True and b.get("pass") is False,
                gained_success=a.get("pass") is False and b.get("pass") is True,
                control_total_images=a["cameras"] + a.get("e31PrefixImages", 0),
                variant_total_images=b["cameras"] + b.get("e31PrefixImages", 0),
                control_total_seconds=a["optimizationSeconds"] + a.get("e31PrefixSeconds", 0),
                variant_total_seconds=b["optimizationSeconds"] + b.get("e31PrefixSeconds", 0),
                **{f"{prefix}_{k}": p.get(k) for prefix, p in (("control", a), ("variant", b)) for k in keys})


def replay(root, control, variant, lookup, name):
    record = paired(control, variant, lookup, name)
    if record is None:
        return None
    a, b = lookup[control], lookup[variant]
    left, right = root / control, root / variant
    encoded = max(abs(x - y) for x, y in zip(a["final"], b["final"], strict=True))
    absolute = abs(a["loss"] - b["loss"])
    relative = absolute / max(1e-30, abs(a["loss"]))
    verdict = a["legal"] == b["legal"] and a["pass"] == b["pass"]

    def trace(filename):
        u, v = at(left, filename), at(right, filename)
        for i, (q, r) in enumerate(zip(u, v)):
            if any(r.get(k) != x for k, x in q.items() if k != "arm"):
                return False, i + 1, q.get("cameras"), r.get("cameras"), q.get("phase", q.get("source"))
        return len(u) == len(v), min(len(u), len(v)) + 1, None, None, ""

    q, d = trace("query-log.csv"), trace("branch-trace.csv")
    state = right / "checkpoint-v2.state"
    modes = ("switch_before", "switch_replayed") if name == "chart_switch" else ("checkpoint_before", "checkpoint_after")
    frames = [right / (m + ".rgb") for m in modes]
    pixels = {}
    if all(p.is_file() for p in frames):
        x, y = (np.fromfile(p, dtype="<f4") for p in frames)
        delta = x.astype(np.float64) - y
        h0, h1 = (at(right, f"{m}.csv")[0] for m in modes)
        pixels = dict(pixel_bytes_equal=sha(frames[0]) == sha(frames[1]),
                      pixel_changed_channels=int(np.count_nonzero(x.view("<u4") != y.view("<u4"))),
                      pixel_peak_error=float(np.max(np.abs(delta))), pixel_rms=float(np.sqrt(np.mean(delta * delta))),
                      atlas_match=all(h0[f"atlas_v{v}"] == h1[f"atlas_v{v}"] for v in range(3)))
    exact = state.is_file() and q[0] and d[0] and encoded == 0 and absolute == 0 and verdict
    approx = state.is_file() and encoded <= 1e-5 and (absolute <= 1e-8 or relative <= .001) and verdict
    classification = "exact" if exact else "approximate" if approx else "outside_tolerance" if state.is_file() else "missing_checkpoint"
    return dict(record, status=classification,
                old_criteria_pass=approx, query_exact=q[0], decisions_exact=d[0], state_file=state.is_file(),
                state_sha256=sha(state) if state.is_file() else "", encoded_max_diff=encoded, f_absolute=absolute,
                f_relative=relative, first_query_difference=None if q[0] else q[1], control_image=q[2], replay_image=q[3],
                first_query_phase=q[4], first_decision_diff=None if d[0] else d[1], **pixels)


def lamp_metrics(key, result, directory, case):
    receipt = directory / "frozen-render-inputs.json"
    if not result.get("final") or not receipt.is_file():
        return
    active = read(receipt)["active"]
    x, z = result["initial"], result["truth"]
    axes = {(int(r["lamp"]), r["coordinate"]): r for r in at(directory, "layout-audit.csv")}
    names = ("positionCm", "intensityRelative", "colorError", "directionDegrees", "outerDegrees", "innerDegrees")
    spots = case.get("e28Spots") or []
    colors = case.get("e28Colors") or []
    cone_start = 4 * len(colors) + sum({"original": 0, "white": 1, "colored": 2}[c] for c in colors)
    for i, lamp in enumerate(active):
        def movement(name):
            axis = axes.get((lamp + 1, name))
            if axis is None or int(axis["encoding_index"]) < 0:
                return 0
            j = int(axis["encoding_index"])
            return (x[j] - z[j]) * (float(axis["maximum"]) - float(axis["minimum"]))
        values = {name: (result.get(name) or [0] * len(active))[i] for name in names}
        angular = (0., 0., 0.)
        if lamp in spots:
            j = cone_start + 5 * spots.index(lamp)
            a, b = x[j:j + 3], z[j:j + 3]
            cross = math.hypot(*(a[(k+1)%3]*b[(k+2)%3] - a[(k+2)%3]*b[(k+1)%3] for k in range(3)))
            angular = (math.degrees(math.atan2(cross, sum(u * v for u, v in zip(a, b)))),
                       80 * abs(x[j + 3] - z[j + 3]), 98 * abs(x[j + 4] - z[j + 4]))
        yield dict(id=key, lamp=lamp + 1, initial_position_cm=100 * math.hypot(*(movement(n) for n in ("X", "Y", "Z"))),
                   initial_relative_intensity=abs(math.expm1(movement("LogIntensity"))),
                   initial_color=max(abs(movement(n)) for n in ("Mired", "LogRedGreen", "LogBlueGreen")),
                   initial_direction_deg=angular[0], initial_outer_deg=angular[1], initial_inner_deg=angular[2], **values)


def export(args, plan, evidence):
    out, dest = args.output, args.dest
    dest.mkdir(parents=True, exist_ok=True)
    root = out / "arms"
    current = {p.parent.name: read(p) for p in root.glob("*/result.json")}
    history = {a["receipt"]: evidence.result(a["receipt"]) for a in plan["historical"]}
    aliases = {key: ref for p in out.glob("aliases-*.json") for key, ref in read(p).items()}
    planned = {a["id"]: a for a in plan["arms"]}
    manifests = sorted(out.glob("manifest-*.json"), key=lambda p: p.stat().st_mtime_ns)
    acted = {a["id"]: a for p in manifests if p.name not in ("manifest-design.json", "manifest-addendum-r1.json")
             for a in read(p).get("arms", [])}
    resolved = {k: c for p in manifests if p.name not in ("manifest-design.json", "manifest-addendum-r1.json")
                for k, c in read(p).get("cases", {}).items() if "e28Target" in c}
    gram_gate = read(out / "gate-gpu-gram.json") if (out / "gate-gpu-gram.json").is_file() else None
    batches = collections.defaultdict(list)
    found, ledger_errors = {}, {}
    status, trials, checkpoints, per_lamp = [], [], [], []
    for key, raw in planned.items():
        a = acted.get(key, raw)
        directory = root / key
        native = current.get(key)
        alias = aliases.get(key, {}).get("native_arm")
        r = native or current.get(alias)
        diagnostic = a["stage"] in DIAGNOSTICS
        desc = dict(id=key, stage=a["stage"], case=a.get("e31OriginalCase", a["case"]), label=a["label"], method=a["method"],
                    budget_s=a["e31Seconds"], cap=a["cap"], seed=a.get("seed", 0), distance_m=a.get("e30Distance", 0),
                    damping=a.get("e31Damping", ""), alias_of=alias, historical_arm=a.get("historical"),
                    shared_prefix=a.get("e31ActualPrefix", ""), cumulative_cap=a.get("e31CumulativeCap", ""),
                    role="fixed_diagnostic" if diagnostic else "short_mechanism" if not a["e31Seconds"] else "recovery")
        if not r:
            if gram_gate and not gram_gate["passed"] and a["stage"] == "U8-timing":
                mark = "blocked_numeric"
            else:
                mark = "checkpoint_saved" if (directory / "checkpoint-v2.state").is_file() else "not_run"
        elif not native:
            mark = "alias" if r["status"] == "completed" else "alias_source_pending"
        elif r["status"] == "completed" or r.get("stop") == "spot_api_and_jacobian":
            if diagnostic:
                mark = "diagnostic_numeric_fail" if "failed" in r["stop"] or r["status"] == "failed" else "completed_diagnostic"
            else:
                mark = "completed_pass" if r["pass"] else "completed_fail"
            candidates, queries = at(directory, "budget-candidates.csv"), at(directory, "budget-queries.csv")
            if errors := native_check(a, r, candidates, queries) + structure_check(a, r, directory):
                ledger_errors[key] = errors
            found[key] = a
            if not diagnostic:
                checkpoints.extend(budget_rows(a, r, candidates))
            per_lamp.extend(lamp_metrics(key, r, directory, resolved.get(a["case"], {})))
        else:
            mark = r["status"]
        record = dict(desc, status=mark, native_receipt=key if native else alias or "",
                      verified=key not in ledger_errors and mark in
                      ("completed_diagnostic", "diagnostic_numeric_fail", "completed_pass", "completed_fail", "alias"),
                      reason=r.get("reason") if r else "")
        status.append(record)
        batches[a["stage"]].append(record)
        if r:
            scalars = {k: v for k, v in r.items() if not isinstance(v, list) and k not in ("id", "case", "stage", "status")}
            angles = {f"max_{k}": max(r.get(k) or [0]) for k in ("directionDegrees", "outerDegrees", "innerDegrees")}
            medians = {f"median_{k}": statistics.median(r[k]) for k in ("positionCm", "intensityRelative", "colorError") if r.get(k)}
            value = r.get("loss")
            refined = r.get("legal") is True and r.get("maxCm", math.inf) <= .5 and r.get("maxRelative", math.inf) <= .005
            trials.append(dict(desc, status=mark, measured_arm=r["id"], **scalars, **angles, **medians,
                               sqrt_f=math.sqrt(value) if value is not None and value >= 0 else "",
                               strict_position_and_power=refined))

    table(dest / "manifest-status.csv", status)
    table(dest / "trials.csv", trials)
    table(dest / "budget-continuation.csv", checkpoints, ("id", "kind", "mark", "state"))
    table(dest / "physical-errors.csv", per_lamp, ("id", "lamp"))
    table(dest / "mixed-recovery.csv", (r for r in trials if r["stage"].startswith(("S-", "C-joint", "C-ladder", "C-independent", "B-independent"))))
    envelope = []
    for r in trials:
        if r["stage"] not in ("D-envelope", "D-confirm", "D-point"):
            continue
        spec = plan["cases"][r["case"]]
        native_case = resolved.get(r["case"], {})
        envelope.append(dict(r, scenario=spec["kind"], requested_distance_m=spec.get("distance"),
                             requested_spot_angle_deg=spec.get("angle"), input_seed=spec.get("seed", native_case.get("e28InputSeed")),
                             gt_seed=spec.get("gt_seed", native_case.get("e28GtSeed")), scene=r.get("config", "").split(":")[0]))
    table(dest / "initialization-envelope.csv", envelope, ("id", "case"))
    pair_tables(out, dest, planned, evidence, aliases, history, current)
    view_cost = []
    for key, a in acted.items():
        branch_ids = a.get("e31MatchImageCosts")
        if key not in current or not branch_ids or any(t not in current for t in branch_ids):
            continue
        branch = min((current[t] for t in branch_ids), key=lambda r: r["loss"])
        restart = current[key]
        view_cost.append(dict(restart=key, branch_ids=branch_ids, best_branch=branch["id"], equal_budget=a["cap"],
                              restarts_images=restart["cameras"], branch_total_images=sum(current[t]["cameras"] for t in branch_ids),
                              best_branch_f=branch["loss"], restart_f=restart["loss"], best_branch_pass=branch["pass"], restart_pass=restart["pass"]))
    table(dest / "view-equal-cost.csv", view_cost, ("restart", "branch_ids", "best_branch"))
    native_tables(out, dest, found, current)

    fixtures = {p.parent.name: read(p) for p in (out / "targets/fixtures").glob("*/fixture.json")}
    dump(dest / "independent-fixtures.json", dict(planned={k: c for k, c in plan["cases"].items()
         if c["kind"] in ("start", "fixture", "neutral")}, realized=fixtures))
    transition = gaps(dest, evidence, history, planned, batches)
    missing = [r for r in status if not r["verified"]]
    gates = dict(complete=not missing, protocol=BASE, verified_native_trials=len(found) - len(ledger_errors),
                 history_receipts=len(evidence.records), e30_references=len(history), ledger_errors=ledger_errors,
                 missing=[dict(id=r["id"], status=r["status"], reason=r["reason"]) for r in missing])
    for filename in ("locked-selection.json", "gate-gpu-gram.json"):
        if (out / filename).is_file():
            gates[Path(filename).stem] = read(out / filename)
    d = [r for r in gather(root, found, ("damping-audit.csv",)) if r["mode"] == "Covariant"]
    gates["B1_equivalence"] = dict(measured=len(d), passed=sum(float(r["relative_raw_step_error"]) <= 1e-8 for r in d))
    cached = [r for stage in ("U6-cache", "U6-positive") for r in batches[stage]]
    complete_cache = bool(cached) and all(r["verified"] for r in cached)
    reuse = sum(current[r["id"]].get("e31ReusedModels", 0) for r in cached if r["verified"])
    gates["U6_real_reuse"] = dict(reused_models=reuse,
                                   reused_columns=sum(current[r["id"]].get("e31ReusedColumns", 0) for r in cached if r["verified"]),
                                   executed_all=complete_cache, exercised_real_reuse=reuse > 0)
    if complete_cache and not reuse:
        gates["complete"] = False
        gates["technical_errors"] = ["U6 reached only the full-FD fallback. No controlled live raw-response reuse was observed."]
    gates["U1_proofs"] = {p.stem: read(p) for p in (out / "provenance").glob("*.json")}
    gates["U7_prior"] = dict(visual_native=sum(r["requirement"] == "U7" for r in plan["historical"]),
                             calibration_valid=sum(r["requirement"] == "U7-F2" for r in plan["historical"]),
                             invalid_gauge=sum(r["treatment"] == "superseded_gauge" for r in transition))
    gates["D3"] = recovery_envelope(dest, envelope, trials, gates.get("locked-selection"))
    dump(dest / "gates.json", gates)
    summary = {stage: dict(collections.Counter(r["status"] for r in batch)) for stage, batch in batches.items()}
    dump(dest / "stage-summary.json", summary)
    copy_provenance(out, dest, manifests, current, found)
    save_archives(args, evidence, plan, planned, current)
    write_readme(dest, summary, gates, trials)
    return gates


def pair_tables(out, dest, planned, evidence, aliases, history, current):
    combined = {**history, **current}
    root = out / "arms"
    pairs, replays = [], []
    for key, a in planned.items():
        name, stage, label = a["case"], a["stage"], a["label"]
        archival = a.get("historical")
        if archival and archival not in combined and archival in evidence.records:
            combined[archival] = evidence.result(archival)
        control = a.get("paired_to") or archival
        if stage == "S-long" and label != "L0":
            control = ident(stage, name, "L0")
        elif stage == "A-order":
            control = ident("S-long", name, f'L{a["e30Distance"]:g}')
        elif stage == "U5-online" and label.startswith("V5"):
            control = ident(stage, name, label.replace("V5", "V3"))
        elif stage in ("G1-timing", "G1-fixed-work", "U8-timing") and label.startswith("GPU"):
            control = ident(stage, name, label.replace("GPU", "CPU"))
        elif stage in ("D-confirm", "D-envelope") and label == "selected":
            control = ident(stage, name, "L0")
        variant = aliases.get(key, {}).get("native_arm", key)
        if control and (p := paired(control, variant, combined, stage)):
            pairs.append(p)
        if archival and control != archival and (p := paired(archival, variant, combined, "historical_budget")):
            pairs.append(p)
        if stage == "A-order" and a["e30Distance"] == a["e31NextDistance"]:
            start = a["e30Distance"]
            alternate = 0 if start else .5
            peer = ident(stage, name, f"{start:g}-to-{alternate:g}" + ("-short" if not a["e31Seconds"] else ""))
            if p := paired(key, peer, combined, "shared_prefix_chart_order"):
                prefix = root / peer / "order-prefix.json"
                pairs.append(dict(p, prefix_sha256=sha(prefix) if prefix.is_file() else ""))
        if stage == "U1-replay" and label == "same-process":
            compare, kind = ident(stage, name, "continuous"), "historical_new_pair"
        elif stage == "G2-method" and label.endswith("-same"):
            compare, kind = ident(stage, name, label.replace("-same", "-continuous")), "method_replay"
        elif stage == "G2-switch" and not label.endswith("-continuous"):
            compare, kind = ident(stage, name, label.rsplit("-", 1)[0] + "-continuous"), "chart_switch"
        else:
            continue
        if p := replay(root, compare, key, current, kind):
            replays.append(p)
    table(dest / "paired-trials.csv", pairs, ("group", "control", "variant"))
    table(dest / "checkpoint-replay.csv", replays, ("group", "control", "variant", "status"))
    timings = collections.defaultdict(list)
    for row in pairs:
        if row["group"] not in ("G1-timing", "G1-fixed-work", "U8-timing"):
            continue
        a = planned[row["variant"]]
        timings[(a["stage"], a["case"])].append(row)
    summary = []
    for (stage, name), batch in timings.items():
        bill = "auditCameras" if stage == "G1-fixed-work" else "cameras"
        same = [r for r in batch if r["target_match"] and r["initial_match"] and r[f"control_{bill}"] == r[f"variant_{bill}"]
                and r["control_models"] == r["variant_models"]]
        value = statistics.median(r["control_optimizationSeconds"] for r in same) if same else None
        device = statistics.median(r["variant_optimizationSeconds"] for r in same) if same else None
        summary.append(dict(stage=stage, case=name, paired=len(batch), same_work=len(same),
                            cpu_median_seconds=value, gpu_median_seconds=device,
                            wall_reduction_fraction=(value-device)/value if value and device else None))
    table(dest / "gpu-timing-summary.csv", summary, ("stage", "case", "paired", "same_work"))


def recovery_envelope(dest, envelope, trials, selection):
    groups = collections.defaultdict(list)
    for row in envelope:
        if row["status"] not in ("completed_pass", "completed_fail"):
            continue
        label = "fixed" if "-fixed-" in row["case"] else "color" if "-color-" in row["case"] else "point"
        groups[(row["stage"], row["scene"], label, row["requested_distance_m"], row["label"])].append(row)
    stats = []
    for (stage, scene, kind, distance, method), batch in groups.items():
        passed = [r for r in batch if r["pass"]]
        stats.append(dict(stage=stage, scene=scene, color_mode=kind, distance_m=distance, method=method,
                          starts=len(batch), independent_gt=len({r["targetSha256"] for r in batch}), passed=len(passed),
                          median_position_cm=statistics.median(r["maxCm"] for r in batch),
                          worst_position_cm=max(r["maxCm"] for r in batch),
                          median_images=statistics.median(r["cameras"] for r in batch),
                          median_seconds=statistics.median(r["optimizationSeconds"] for r in batch),
                          median_first_incumbent_images=statistics.median(r["firstIncumbentCamera"] for r in passed) if passed else None,
                          median_first_incumbent_seconds=statistics.median(r["firstIncumbentSeconds"] for r in passed) if passed else None,
                          stop_counts=dict(collections.Counter(r["stop"] for r in batch))))
    table(dest / "initialization-envelope-summary.csv", stats, ("stage", "scene", "color_mode", "distance_m", "method"))
    chosen = selection["selected"] if selection else None
    action = "L0" if chosen == "L0" else "selected"
    tested = [r for r in envelope if r["label"] == action and r["status"] in ("completed_pass", "completed_fail")]
    fixed = [r for r in tested if r["requested_distance_m"] == .2 and "-fixed-" in r["case"] and r["pass"]]
    color = [r for r in tested if r["stage"] == "D-confirm" and "-color-" in r["case"] and r["pass"]]
    points = [r for r in envelope if r["stage"] == "D-point" and r["label"] == "independent"]
    spots = [r for r in trials if r["case"] in SPOT and
             (r["stage"] == "S-long" and r["label"] == "L0" if chosen == "L0" else
              r["stage"] == "B-online" and r["label"] == chosen)]
    return dict(method=chosen, measured_mixed_starts=len(tested), fixed_twenty_cm_passes=len(fixed),
                fixed_twenty_cm_distinct_gt=len({r["targetSha256"] for r in fixed}),
                new_color_gt_passes=len({r["targetSha256"] for r in color}),
                point_controls_measured=len(points), point_controls_passed=sum(r["pass"] for r in points),
                spot_controls_measured=len(spots), spot_controls_passed=sum(r["pass"] for r in spots),
                design_gate_pass=len(tested) == 20 and len({r["targetSha256"] for r in fixed}) >= 2 and
                len(color) > 0 and len(points) == len(spots) == 2 and all(r["pass"] for r in (*points, *spots)))


def native_tables(out, dest, found, current):
    sources = {
        "termination-audit.csv": ("termination-trials.csv", "termination-restart.csv"),
        "chart-switch.csv": ("chart-switch.csv",),
        "chart-switch-trace.csv": ("branch-trace.csv",),
        "decoupled-damping.csv": ("damping-models.csv", "damping-audit.csv"),
        "damping-equivalence.csv": ("damping-audit.csv",),
        "oracle-diagnostics.csv": ("oracle-normal.csv", "oracle-proposals.csv", "e31-view-branches.csv"),
        "view-metrics.csv": ("view-metrics.csv",), "visual-stop.csv": ("visual-stop.csv",),
        "gpu-parity.csv": ("gpu-parity.csv", "spot-gpu-acceptance.csv", "gpu-b2-parity.csv"),
        "dynamic-distance.csv": ("dynamic-chart.csv",), "gpu-gram-parity.csv": ("gpu-gram-parity.csv",),
        "gpu-gram-timing.csv": ("profiling.csv", "gpu-gram-cost.csv"),
        "gpu-timing.csv": ("profiling.csv",), "response-cache.csv": ("response-cache.csv",),
        "camera-matrices.csv": ("observation-cameras.csv",),
        "observation-normal.csv": ("observation-normal.csv",),
        "observation-weak-scan.csv": ("observation-weak-scan.csv",),
        "cma-handoff.csv": ("cma-handoff.csv",),
    }
    stage_limit = {
        "chart-switch-trace.csv": {"A-order", "A-snapshot", "A-fresh-hot", "A-fresh-cold", "G2-switch"},
        "gpu-timing.csv": {"G1-timing", "G1-fixed-work"}, "gpu-gram-timing.csv": {"U8-timing", "U8-parity"},
    }
    root = out / "arms"
    for filename, members in sources.items():
        ids = [k for k, v in found.items() if filename not in stage_limit or v["stage"] in stage_limit[filename]]
        data = list(gather(root, ids, members))
        if filename == "damping-equivalence.csv":
            data = [r for r in data if r["mode"] == "Covariant"]
        elif filename == "cma-handoff.csv":
            data = [r for key in ids if found[key]["policy"] == "e29-cma" for r in cma_handoff(root / key, current[key])]
        elif filename == "view-metrics.csv":
            for row in data:
                if found[row["arm"]].get("e30FitViews") == 3 and row["width"] == "896" and row["view"] in ("3", "4"):
                    row["native_role"] = row["role"]
                    row["role"] = "additional_observation_retake"
        elif filename == "visual-stop.csv":
            data.extend(dict(r, evidence_file="E30/visual-stop.csv") for r in rows(E30 / "visual-stop.csv"))
            for key in ids:
                if found[key]["stage"] not in ("U7-visual", "A-snapshot"):
                    continue
                rec = current[key]
                pixels = at(root / key, "view-metrics.csv")
                for state in ("initial", "final"):
                    fit = [x for x in pixels if x["role"] == "fit_retake" and x["state"] == state]
                    if len(fit) != 3:
                        continue
                    log = [float(x["log_nrmse"]) for x in fit]
                    display = [float(x["display_nrmse"]) for x in fit]
                    data.append(dict(arm=key, phase=f"{state}_retake", f=rec["initialLoss"] if state == "initial" else rec["loss"],
                                     log_by_view=log, display_by_view=display, worst_log=max(log), worst_display=max(display),
                                     strict=max(log) <= .005 and max(display) <= .005,
                                     practical=max(log) <= .02 and max(display) <= .01,
                                     evidence_file="E31/view-metrics.csv"))
        elif filename == "chart-switch.csv":
            for key, a in found.items():
                state = root / key / "shared-prefix.json"
                if state.is_file():
                    data.append(dict(read(state), arm=key, trigger="archived_hot_prefix"))
                if a["stage"] in ("A-snapshot", "A-fresh-cold"):
                    r = current[key]
                    data.append(dict(arm=key, trigger="historical_cold_restart" if a["stage"] == "A-snapshot" else "new_prefix_cold_restart",
                                     cameras=r["e31PrefixImages"], elapsed_s=r["e31PrefixSeconds"], to_m=a["e30Distance"],
                                     f=r["loss"], theta=r["final"]))
        table(dest / filename, data, ("arm",))


def gaps(dest, evidence, history, planned, batches):
    previous = {r["id"]: r for r in rows(E30 / "manifest-status.csv")}
    linked = collections.defaultdict(list)
    for a in planned.values():
        if a.get("historical"):
            linked[a["historical"]].append(a["id"])
    records = []
    for key, r in evidence.records.items():
        stage = r["stage"]
        superseded = stage == "F-reference" and key.endswith(("-fixed_power-fixed_power", "-nominal_color-nominal_color"))
        kind = "superseded_gauge" if superseded else "reused_reference" if key in history else "context"
        records.append(dict(old_requirement=stage, e30_receipt=key, e30_status=previous.get(key, {}).get("status", "archived"),
                            e31_arm=";".join(linked[key]), treatment=kind,
                            witness=r["members"].get("result.json", {}).get("sha256"), remaining=""))
    for key, stages in GAPS.items():
        batch = [r for stage in stages for r in batches[stage]]
        missing = [r["id"] for r in batch if not r["verified"]]
        records.append(dict(old_requirement=key, e30_status=previous.get(key, {}).get("status", "registered_gap"),
                            e31_arm=";".join(r["id"] for r in batch),
                            treatment="pending" if missing else "covered", witness="manifest-status.csv", remaining=";".join(missing)))
    table(dest / "e30-gap-ledger.csv", records)
    return records


def copy_provenance(out, dest, manifests, current, found):
    source = list(out.glob("source-*.json"))
    runs = list(out.glob("process-*.json"))
    for path in [*manifests, *source, *runs, *out.glob("native-source-*.zip"), *out.glob("pipeline-issues-*.json"),
                 *out.glob("aliases-*.json"), *out.glob("locked-selection.json"), *out.glob("gate-gpu-gram.json")]:
        shutil.copyfile(path, dest / path.name)
    shutil.copyfile(out / "manifest-design.json", dest / "protocol-r1.json")
    revisions = {read(p)["code"]: read(p)["revision"] for p in source}
    environment = dict(read(E30 / "render-environment.json"), experiment="E31", e30_baseline=BASE,
                       run_observations=sorted({f'{r["gpu"]} / {r["driver"]}' for k in found
                                                for r in at(out / "arms" / k, "target.csv")}))
    dump(dest / "render-environment.json", environment)
    rejected = {}
    for p in out.glob("unity-*.log"):
        with p.open(encoding="utf-8", errors="replace") as f:
            messages = [s.rstrip() for s in f if "error CS" in s or "E27 FAIL " in s]
        if messages:
            q = dest / p.name.replace(".log", "-errors.log")
            q.write_text("\n".join(dict.fromkeys(messages)) + "\n", encoding="utf-8")
            rejected[q.name] = len(set(messages))
    dump(dest / "execution-revisions.json", dict(base=BASE, code_revisions=revisions,
         arms={r["id"]: revisions.get(r["sourceSha256"], "") for r in current.values() if r.get("sourceSha256")},
         processes={p.name: read(p) for p in runs}, errors=rejected))


def save_archives(args, evidence, plan, planned, current):
    out, dest = args.output, args.dest
    input_archive, native_archive, superseded, receipts = {}, {}, {}, {}
    if not args.tables_only:
        inputs = []
        for metadata in sorted((out / "targets").glob("*.json")):
            if metadata.stem not in evidence.targets:
                inputs.extend((p.relative_to(out).as_posix(), p) for p in (metadata, metadata.with_suffix(".rgb")))
        inputs.extend((p.relative_to(out).as_posix(), p) for p in (out / "targets/fixtures").glob("*/*") if p.is_file())
        input_archive = zip_sources(dest, "new-inputs", inputs, encode_targets=True)
        native = []
        for key in planned:
            directory = out / "arms" / key
            if not directory.is_dir() or (key not in current and not (directory / "checkpoint-v2.state").is_file()):
                continue
            records = {}
            for p in sorted(directory.iterdir()):
                if p.is_file() and not p.name.endswith(".pending"):
                    member = p.relative_to(out).as_posix()
                    native.append((member, p))
                    records[p.name] = dict(member=member, sha256=sha(p))
            receipts[key] = records
        native_archive = zip_sources(dest, "native-ledger", native)
        retired = [(p.relative_to(out).as_posix(), p) for p in (out / "superseded").glob("*/*/*") if p.is_file()]
        superseded = zip_sources(dest, "superseded-native", retired)
    dump(dest / "evidence-index.json", dict(base=BASE, native=native_archive, inputs=input_archive, superseded=superseded, receipts=receipts,
         e30_index_sha256=sha(E30 / "evidence-index.json"), inherited_target_count=len(evidence.targets),
         historical=[dict(r, result_sha256=evidence.records[r["receipt"]]["members"]["result.json"]["sha256"])
                     for r in plan["historical"]], design_sha256=sha(out / "manifest-design.json")))


def write_readme(dest, summary, gates, trials):
    count = sum(sum(stage.values()) for stage in summary.values())
    description = [
        "# E31 原生灯光恢复批量实验",
        "",
        f"使用 E30 冻结基线 0480fba，环境为 Unity 2022.3.62f3c1、URP 14.0.12 和 RTX 4070 Ti SUPER。"
        f"计划登记 {count} 条，已有 {gates['verified_native_trials']} 份通过台账核验的原生回执。"
        f"历史索引包含 {gates['history_receipts']} 条 E30 回执，其中 {gates['e30_references']} 条在本轮作为历史证据引用。",
        "",
        "主恢复臂计入真实优化墙钟。冻结目标、预热、审计和最终复拍各有台账。"
        "图数和时间检查点取已到达阈值以内最低的合法完整训练 F，未到达记为 unreached。",
        "",
        "## 执行覆盖",
        "",
        "| 阶段 | 通过 | 未达到物理门槛 | 固定诊断 | 同法复用 | 其余 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage, totals in summary.items():
        shown = [totals.get(k, 0) for k in ("completed_pass", "completed_fail", "completed_diagnostic", "alias")]
        description.append(f"| {stage} | " + " | ".join(map(str, (*shown, sum(totals.values()) - sum(shown)))) + " |")
    description += ["", "## 长预算和历史对照", "",
                    "| 起点 | 图类型 | 相机图 | 优化秒 | 停止 | 物理通过 |",
                    "|---|---|---:|---:|---|---|"]
    for r in trials:
        if r["stage"] == "S-long" and r["status"].startswith("completed"):
            description.append(f'| {r["case"]} | {r["label"]} | {r["cameras"]} | {r["optimizationSeconds"]:.2f} | {r["stop"]} | {"是" if r["pass"] else "否"} |')
    complete = [r for r in trials if r["status"] in ("completed_pass", "completed_fail")]
    long_mixed = [r for r in complete if r["stage"] == "S-long" and r["case"].startswith("complex-mix") and r["pass"]]
    if long_mixed:
        description += ["", "原混合起点中通过的单一坐标长跑如下。", ""]
        for r in long_mixed:
            description.append(f'- {r["case"]} {r["label"]} 在第 {r["firstIncumbentCamera"]:,} 图达到物理门槛，'
                               f'首次达标耗时 {r["firstIncumbentSeconds"]:.1f} 秒。最终最大位置误差 {r["maxCm"]:.3f} cm。')
    for stage, message in (("S-cma", "原起点固定种子 CMA→LM"), ("C-independent-cma", "独立起点固定种子 CMA→LM"),
                           ("S-stop", "停止规则和一次同坐标重建")):
        batch = [r for r in complete if r["stage"] == stage]
        if batch:
            description += ["", f'{message}共有 {sum(r["pass"] for r in batch)}/{len(batch)} 个实测试次物理达标。']
    if selection := gates.get("locked-selection"):
        description += ["", "## 机制与独立验证", "",
                        f'独立确认前锁定的方法是 {selection["selected"]}。成功控制、独立收益和历史起点对照见 [选择回执](locked-selection.json)。']
        if gates["B1_equivalence"]["measured"]:
            b = gates["B1_equivalence"]
            description += ["", f'B1 物理步等价检查通过 {b["passed"]}/{b["measured"]} 个状态。B2 的旧独立起点新增通过数为 '
                            f'{len(selection["candidates"]["B2"]["independent_new"])}。']
        pairs = [r for r in rows(dest / "paired-trials.csv") if r["group"] == "shared_prefix_chart_order"]
        if pairs:
            gained = sum(r["gained_success"] == "True" for r in pairs)
            lost = sum(r["lost_success"] == "True" for r in pairs)
            description += ["", f'共有 {len(pairs)} 对使用同一真实前缀的图类型比较。切换比原图冷重启多恢复 {gained} 个，'
                            f'退化 {lost} 个。长预算和图数对照的明细见 [配对结果](paired-trials.csv)。']
        d = gates["D3"]
        if d["measured_mixed_starts"]:
            decision = "通过" if d["design_gate_pass"] else "尚未通过"
            description += ["", f'D3 设计门槛{decision}。已计量 {d["measured_mixed_starts"]}/20 个独立冷启动。'
                            f'20 cm 固定颜色档的达标结果来自 {d["fixed_twenty_cm_distinct_gt"]} 套 GT，'
                            f'彩色确认集中达标的新 GT 有 {d["new_color_gt_passes"]} 套。明细见 [恢复范围统计](initialization-envelope-summary.csv)。']
            if d["design_gate_pass"]:
                description += ["", "下一阶段可在固定灯数下小规模评估 Candidate 初值质量，主对照采用球面 C3-A 和 300 秒 Research。"
                                "旧独立 GT 的 D1 起点保留为恢复范围的反例。"]
    if result := gates.get("U6_real_reuse"):
        if result["exercised_real_reuse"]:
            description += ["", f'在线缓存累计复用了 {result["reused_models"]} 个模型中的 {result["reused_columns"]} 列。'
                            "原生台账同时记录了无复用的回退、探测费用与物理结果。见 [HDR 响应复用](response-cache.csv)。"]
    if timings := rows(dest / "gpu-timing-summary.csv"):
        description += ["", "## 计时", "",
                        "CPU/GPU 配对的耗时差仅汇总了实际相机成本及完整模型数相同的重复。"
                        "不同轨迹仍保留在逐次计时和配对表中。见 [配对计时](gpu-timing-summary.csv)。"]
    switch = [r for r in rows(dest / "checkpoint-replay.csv") if r["group"] == "chart_switch"]
    if switch:
        same = [r for r in switch if r["variant"].endswith("-same")]
        cross = [r for r in switch if r["variant"].endswith("-cross")]
        outside = [r for r in cross if r["status"] == "outside_tolerance"]
        description += ["", "## 断点回放", "",
                        f'同进程图切换有 {sum(r["status"] == "exact" for r in same)}/{len(same)} 对逐位一致。'
                        f'跨进程图切换有 {len(outside)}/{len(cross)} 对超出预注册数值容差。'
                        "保存了逐查询首次分歧、固定灯阵像素差和状态文件散列。见 [断点回放](checkpoint-replay.csv)。"]
    if gates["missing"]:
        reasons = collections.Counter(a["status"] for a in gates["missing"])
        description += ["", "## 仍需核对", "",
                        "未通过完整性验收的记录按实际状态登记。见 [缺口与核验](gates.json)。", ""]
        description.extend(f'- {kind} {count} 条' for kind, count in sorted(reasons.items()))
    description += ["", "## 复验", "",
                    "在仓库根目录用 Python 3.12 执行以下命令，先冻结计划和独立灯阵，再从隔离 Unity 项目运行。",
                    "",
                    "    python mvp/blackbox_e31.py plan",
                    "    python mvp/blackbox_e31.py capture --sync --revision r3",
                    "    python mvp/blackbox_e31.py pipeline --revision r3",
                    "    python mvp/blackbox_e31_report.py verify",
                    "",
                    "各臂的实际执行版本见 [执行版本](execution-revisions.json)。需要复现某一旧版本时，使用对应的 native-source ZIP 和源文件清单。",
                    "",
                    "执行清单与缺口见 [试次状态](manifest-status.csv) 和 [E30 缺口核对](e30-gap-ledger.csv)。"
                    "归档、继承目标和原生回执由 [证据索引](evidence-index.json) 关联。"]
    (dest / "README.md").write_text("\n".join(description) + "\n", encoding="utf-8")


def verify(dest):
    idx = read(dest / "evidence-index.json")
    gates = read(dest / "gates.json")
    missing = gates["missing"]
    errors = []
    if not text_digest_matches(E30 / "evidence-index.json", idx["e30_index_sha256"]):
        errors.append("E30 evidence anchor changed")
    if not text_digest_matches(dest / "manifest-design.json", idx["design_sha256"]):
        errors.append("E31 manifest digest changed")
    protocol = read(dest / "manifest-design.json")
    supplements = [a for p in dest.glob("manifest-addendum-*.json") for a in read(p).get("arms", [])]
    planned = {a["id"]: a for a in [*protocol["arms"], *supplements]}
    status = {r["id"]: r for r in rows(dest / "manifest-status.csv")}
    if set(planned) != set(status):
        errors.append("status ledger does not cover the frozen trial ids")
    for rev in dest.glob("source-*.json"):
        receipt = read(rev)
        path = dest / ("native-source-" + receipt["revision"] + ".zip")
        if not path.is_file():
            errors.append(f"{rev.name}: executable source archive missing")
            continue
        with zipfile.ZipFile(path) as z:
            expected = {k: v for k, v in receipt["source"].items() if k.startswith("Assets/LightingMvp/") and not k.endswith(".meta")}
            if set(z.namelist()) != set(expected) or any(hashlib.sha256(z.read(p)).hexdigest() != h for p, h in expected.items()):
                errors.append(f"{rev.name}: executable source differs from the frozen digest")
    raw = {}
    for archives in (idx["native"], idx["inputs"], idx.get("superseded", {})):
        for filename, entry in archives.items():
            path = dest / filename
            if not path.is_file() or sha(path) != entry["sha256"]:
                errors.append(f"{filename}: archive changed")
                continue
            with zipfile.ZipFile(path) as z:
                if sorted(z.namelist()) != sorted(entry["members"]):
                    errors.append(f"{filename}: archive member list changed")
                raw.update({member: path for member in z.namelist()})
    grouped = collections.defaultdict(list)
    for key, files in idx["receipts"].items():
        for member in files.values():
            if member["member"] not in raw:
                errors.append(f'{key}: missing {member["member"]}')
            else:
                grouped[raw[member["member"]]].append(member)
    for path, files in grouped.items():
        with zipfile.ZipFile(path) as z:
            for member in files:
                if hashlib.sha256(z.read(member["member"])).hexdigest() != member["sha256"]:
                    errors.append(f'{member["member"]}: receipt digest changed')
    def native_bytes(key, name):
        member = idx["receipts"].get(key, {}).get(name, {}).get("member")
        if member not in raw:
            return b""
        with zipfile.ZipFile(raw[member]) as z:
            return z.read(member)

    for key, row in status.items():
        if row["verified"] != "True" or row["status"] == "alias":
            if row["status"] == "alias" and status.get(row["native_receipt"], {}).get("verified") != "True":
                errors.append(f"{key}: alias lacks a verified native arm")
            continue
        payload = native_bytes(key, "result.json")
        if not payload:
            errors.append(f"{key}: verified native result absent")
            continue
        arm = dict(planned[key], cap=int(row["cap"]), e31Seconds=float(row["budget_s"]),
                   e31CumulativeCap=int(row["cumulative_cap"]) if row.get("cumulative_cap") else 0)
        def journal(name):
            return list(csv.DictReader(native_bytes(key, name).decode("utf-8-sig").splitlines()))
        for failure in native_check(arm, json.loads(payload), journal("budget-candidates.csv"), journal("budget-queries.csv")):
            errors.append(f"{key}: {failure}")
    targets = {p.removeprefix("targets/").removesuffix(".rgb.xor32shuffle"): p
               for p in raw if p.startswith("targets/") and p.endswith(".rgb.xor32shuffle")}
    old_targets = read(E30 / "evidence-index.json")["targets"]
    for key, recipe in read(dest / "independent-fixtures.json")["realized"].items():
        if not recipe.get("e28Failure") and recipe["e28Target"] not in targets and recipe["e28Target"] not in old_targets:
            errors.append(f"{key}: raw target archive missing")
    for target, member in targets.items():
        with zipfile.ZipFile(raw[member]) as z:
            data = decode_target(z.read(member))
        meta_member = f"targets/{target}.json"
        if meta_member not in raw:
            errors.append(f"{target}: target metadata missing")
            continue
        with zipfile.ZipFile(raw[meta_member]) as z:
            meta = json.loads(z.read(meta_member))
        if (meta["id"] != target or hashlib.sha256(data).hexdigest() != meta["framesSha256"] or
            hashlib.sha256(data[:3 * 448 * 256 * 12]).hexdigest() != meta["hash"]):
            errors.append(f"{target}: decoded target differs from metadata")
    errors.extend(f"{k}: {v}" for k, v in gates["ledger_errors"].items())
    errors.extend(gates.get("technical_errors", []))
    if not idx["receipts"]:
        errors.append("missing native receipt archives")
    print(f"{len(errors)} verification errors, {len(missing)} required arms unresolved")
    for problem in errors[:40]:
        print(problem)
    return not errors and not missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("export", "verify"))
    p.add_argument("--output", type=Path, default=ROOT / "results/e31")
    p.add_argument("--dest", type=Path, default=ROOT / "docs/blackbox-e31")
    p.add_argument("--requirements", type=Path, default=Path.home() / "Downloads/E31_experiment_requirements_v2.md")
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    if args.command == "verify":
        if not verify(args.dest):
            p.exit(1)
    else:
        evidence = E30Evidence()
        plan = lock_plan(args, evidence)
        gates = export(args, plan, evidence)
        print(f'{gates["verified_native_trials"]} verified native receipts, {len(gates["missing"])} unresolved')
        if not gates["complete"] and not args.tables_only:
            p.exit(1)


if __name__ == "__main__":
    main()
