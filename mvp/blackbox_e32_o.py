"""E32-O: preregistered, foreground native Unity recovery and fixed-state audits."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import zipfile
from pathlib import Path

from blackbox_e24 import ROOT, manifest as project_manifest
from blackbox_e26 import digest, dump, read, rows
from blackbox_e29 import sha
from blackbox_e29_report import decode_target
from blackbox_e30 import SCENES, freeze
from blackbox_e31 import E30, E30Evidence, invoke

BASE = "96457d7a56842b6a8d0c1bdfe38dc11fab444c65"
BACKEND = "E31-L0/C3-C3A/stable-GPU-FD/CPU-Gram/SignedLog/StrictCollider"
E31 = ROOT / "docs/blackbox-e31"
SRC = ROOT / "Light"
OVERLAY = ("E27Study", "E27Search", "E28Search", "E28Fixtures", "E31Fixtures", "E32Input", "E32Curvature")
R = {
    "OK20": "R-OK20-baseline",
    "point-color-42D": "R-color-full-911-xyziuv-baseline",
    "double-spot-color": "S-long-complex-double-C-p2-L0",
    "room-color-48D": "D-confirm-confirm-room-color-p1-L0",
}
MIXED = {"fixed": "envelope-fixed-2411-10", "color": "envelope-color-2421-10"}
POINT = {"room": "confirm-room-color-p1", "complex": "confirm-complex-color-p1"}
POINT_SEEDS = (32011, 32017)


class History:
    def __init__(self, output):
        self.out = output
        self.e30 = E30Evidence()
        self.index = read(E31 / "evidence-index.json")
        self.trials = {r["id"]: r for r in rows(E31 / "trials.csv")}
        self.manifests = {s: p for s, p in (
            ("D-envelope", "D-envelope-r3"), ("D-confirm", "D-confirm-r3"), ("S-long", "S-long-r1"))}
        self.members = {m: fname for kind in ("native", "inputs") for fname, entry in self.index[kind].items()
                        for m in entry["members"]}

    def member(self, name):
        with zipfile.ZipFile(E31 / self.members[name]) as archive:
            return archive.read(name)

    def e31_result(self, arm):
        entry = self.index["receipts"][arm]["result.json"]
        payload = self.member(entry["member"])
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"E31 receipt integrity failure: {arm}")
        return json.loads(payload)

    def e31_case(self, stage, case):
        path = E31 / f"manifest-{self.manifests[stage]}-realized.json"
        c = read(path)["cases"][case]
        if c.get("e28Failure"):
            raise ValueError(f"Historical fixture not realized: {case}")
        return dict(c, e28Fixture="")

    def case(self, arm, target=True):
        if arm in self.e30.records:
            c, r = self.e30.case(arm, arm), self.e30.result(arm)
        else:
            t = self.trials[arm]
            c, r = self.e31_case(t["stage"], t["case"]), self.e31_result(arm)
        for name in ("truth", "initial"):
            if max(abs(a-b) for a, b in zip(c[name], r[name], strict=True)) > 4e-16:
                raise ValueError(f"Historical rig mismatch: {arm}/{name}")
        if target:
            self.install(c["e28Target"], r["targetSha256"])
        return c, r

    def install(self, key, expected):
        if key in self.e30.targets:
            self.e30.install_target(key, self.out)
        else:
            stem = f"targets/{key}"
            path = self.out / (stem + ".rgb")
            path.parent.mkdir(parents=True, exist_ok=True)
            meta = json.loads(self.member(stem + ".json"))
            if not path.is_file():
                path.write_bytes(decode_target(self.member(stem + ".rgb.xor32shuffle")))
            if sha(path) != meta["framesSha256"]:
                raise ValueError(f"Frozen HDR hash mismatch: {key}")
            freeze(path.with_suffix(".json"), meta)
        if read(self.out / "targets" / f"{key}.json")["hash"] != expected:
            raise ValueError(f"Frozen training hash mismatch: {key}")


def setup(args, history, *, project_root=None, extra_sources=(), pinned_sources=None):
    p = args.project
    if not p.is_relative_to((project_root or ROOT / "tmp/e32-o").resolve()) or (p / "Temp/UnityLockfile").exists():
        raise ValueError(f"Use an unlocked project under {project_root or ROOT / 'tmp/e32-o'}")
    args.output.mkdir(parents=True, exist_ok=True)
    if not (p / ".e32-o").exists():
        for filename, entry in history.e30.index["assets"].items():
            archive = E30 / filename
            if sha(archive) != entry["sha256"]:
                raise ValueError(f"Frozen Unity asset archive changed: {filename}")
            with zipfile.ZipFile(archive) as z:
                for member in entry["members"]:
                    _, expected, rel = member.split("/", 2)
                    dest = (p / rel).resolve()
                    if p not in dest.parents or rel.split("/")[0] not in {"Assets", "Packages", "ProjectSettings"}:
                        raise ValueError(f"Invalid Unity asset path: {rel}")
                    payload = z.read(member)
                    if hashlib.sha256(payload).hexdigest() != expected:
                        raise ValueError(f"Frozen Unity asset changed: {rel}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(payload)
        archive = args.output / "frozen-source.zip"
        subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), BASE,
                        "Light/Assets/LightingMvp"], cwd=ROOT, check=True)
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if not entry.is_dir():
                    path = p / entry.filename.removeprefix("Light/")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(z.read(entry))
        if args.package_cache.is_dir():
            shutil.copytree(args.package_cache, p / "Library/PackageCache", dirs_exist_ok=True)
        (p / ".e32-o").write_text(BASE, encoding="ascii")
    exact_asset = "Assets/ClassroomScale/tex_023.jpg"
    expected_asset = read(E31 / "source-r3.json")["source"][exact_asset]
    dest_asset = p / exact_asset
    if not dest_asset.exists():
        local_assets = (SRC / exact_asset, ROOT / "tmp/e24-work/project" / exact_asset)
        exact = next((f for f in local_assets if f.is_file() and sha(f) == expected_asset), None)
        if exact:
            shutil.copyfile(exact, dest_asset)
        else:
            archive = ROOT / "docs/blackbox-e32-o/frozen-asset-supplement.zip"
            if archive.is_file():
                with zipfile.ZipFile(archive) as z:
                    payload=z.read(exact_asset)
                if hashlib.sha256(payload).hexdigest()!=expected_asset:
                    raise ValueError("Published Classroom supplement hash does not match E31")
                dest_asset.write_bytes(payload)
    if dest_asset.exists() and sha(dest_asset) != expected_asset:
        raise ValueError("Restored Classroom texture does not match the frozen E31 bytes")
    for f in OVERLAY:
        rel = Path(f"Assets/LightingMvp/Editor/{f}.cs")
        if (SRC / rel).is_file():
            shutil.copyfile(SRC / rel, p / rel)
    for rel in extra_sources:
        rel = Path(rel)
        shutil.copyfile(SRC / rel, p / rel)
    for rel, exact in (pinned_sources or {}).items():
        shutil.copyfile(exact, p / rel)
    src = project_manifest(p)
    src.update({path: sha(p / path) for path in SCENES.values()})
    expected = read(E31 / "source-r3.json")["source"]
    for path in SCENES.values():
        if src[path] != expected[path]:
            raise ValueError(f"Scene drift: {path}")
    # Only executable source/assets enter this identity; Unity may write generated metadata on import.
    spec = {k: v for k, v in src.items() if k.startswith("Assets/LightingMvp/") and not k.endswith(".meta")}
    source = {"revision": args.revision, "code": digest(spec), "source": spec,
              "scenes": {k: src[v] for k, v in SCENES.items()}, "baseline": BASE,
              "supplemented_assets": {exact_asset:expected_asset} if dest_asset.exists() else {},
              "urp": read(p / "Packages/packages-lock.json")["dependencies"]["com.unity.render-pipelines.universal"]["version"]}
    freeze(args.output / f"source-{args.revision}.json", source)
    use = args.output / f"source-overlay-{args.revision}.zip"
    if not use.is_file():
        with zipfile.ZipFile(use,"w",zipfile.ZIP_DEFLATED) as z:
            overlay_files = [f"Assets/LightingMvp/Editor/{name}.cs" for name in OVERLAY]
            for rel in dict.fromkeys([*overlay_files, *extra_sources]):
                if (p / rel).is_file():
                    z.write(p / rel, rel)
    return source


def factor(case, label):
    """Copy initial components from the exact archived 10cm/5deg start."""
    gt, init = case["truth"], case["initial"]
    x = list(gt)
    if label == "A0":
        return list(init)
    n = len(case["e28Colors"])
    spot = len(gt) - 5 * len(case["e28Spots"])
    for i in case["active"]:
        k = i * 4
        if label in ("A1", "A5", "A6"):
            x[k:k+3] = init[k:k+3]
        if label == "A3":
            x[k+3] = init[k+3]
    if label in ("A2", "A5", "A6"):
        for j in range(spot, len(gt), 5):
            x[j:j+3] = init[j:j+3]
    if label == "A4":
        x[n*4:spot] = init[n*4:spot]
    return x


def trial_arm(group, case, *, single=False, save=False, **kw):
    return dict(id=case["id"], case=case["id"], stage=group, method="C3", policy="e31-lm",
                e28=True, e31Ledger=True, e31Seconds=300, cap=1_000_000, e30WorldTrust=True,
                e28AnchorDirection=True, e30StableNumeric=True, gpu=True, e30FitViews=3,
                e32InputAudit=True, e32SingleView=single, e28Save=save, **kw)


def construct(args, h):
    cases, arms, historical = {}, [], []

    def add(key, case, group, **kw):
        c = dict(case, id=key)
        c["scene_sha256_actual"] = read(E31 / "source-r3.json")["source"][SCENES[c["scene"]]]
        cases[key] = c
        arms.append(trial_arm(group, c, **kw))

    for role, arm in R.items():
        c, r = h.case(arm)
        if not r["pass"]:
            raise ValueError(f"Regression control is not a historical success: {arm}")
        add(f"OR-{role}", dict(c, e32Historical=arm), "O-R", save=True)
    for mode, key in MIXED.items():
        c, _ = h.case(f"D-envelope-{key}-L0")
        for variant in ("A0", "A1", "A2", "A3", "A4", "A5", "A6"):
            if variant == "A4" and mode == "fixed":
                continue
            x = dict(c, initial=factor(c, variant), e32Factor=variant, e32Family=mode,
                     e32Historical=f"D-envelope-{key}-L0")
            if variant == "A6":
                x.update(e28Fixture="e31-neutral")
            add(f"OA-{mode}-{variant}", x, "O-A", save=variant in ("A0", "A1", "A5", "A6"))
        for cm, angle in ((5, 2), (20, 10)):
            # Reuse the exact E31 archived direction at every tier (including the Spot tangent azimuth).
            gt, init = c["truth"], c["initial"]
            x = factor(c, "A5")
            for i in c["active"]:
                for j in range(4*i, 4*i+3):
                    x[j] = gt[j] + (init[j] - gt[j]) * cm / 10
            start = len(gt) - 5 * len(c["e28Spots"])
            for j in range(start, len(gt), 5):
                a, b = gt[j:j+3], init[j:j+3]
                dot = sum(v*w for v, w in zip(a, b)) / (math.sqrt(sum(v*v for v in a))*math.sqrt(sum(w*w for w in b)))
                t = math.acos(max(-1, min(1, dot)))
                left, right = math.sin(t*(1-angle/5))/math.sin(t), math.sin(t*angle/5)/math.sin(t)
                u = [left*v+right*w for v, w in zip(a, b)]
                norm = math.sqrt(sum(v*v for v in u))
                x[j:j+3] = [v/norm for v in u]
            add(f"OB-mixed-{mode}-{cm:02d}", dict(c, initial=x, e28Fixture="e31-neutral", e28Distance=cm/100,
                e28PerturbDegrees=angle, e32Family=mode, e32Historical=f"D-envelope-{key}-L0"), "O-B", save=True)
    for scene, key in POINT.items():
        p = h.e31_case("D-confirm", key)
        n = len(p["e28Colors"])
        c = dict(p, active=[0, 2, 5], e28Axes=["xyziuv"]*n, e28Spots=[], e32PointOnly=True,
                 e28Fixture="e32-point", truth=p["truth"][:n*6], e28IntensityStep=0, e28ColorStep=0,
                 e28PerturbDegrees=0, e32Family=scene, e32Historical=key)
        c["e28Target"] = digest(["E32-O:Point-only:v1", scene, c["truth"], c["active"], c["scene_sha256_actual"]])
        for seed in POINT_SEEDS:
            for cm in (5, 10, 20):
                add(f"OB-point-{scene}-{seed}-{cm:02d}", dict(c, initial=c["truth"], e28InputSeed=seed,
                    e28Distance=cm/100), "O-B", single=True, save=(seed == POINT_SEEDS[0]))
    for t in h.trials.values():
        if t["stage"] in ("D-envelope", "D-confirm") and t["label"] == "L0":
            c, r = h.case(t["id"], target=False)
            historical.append(dict(arm=t["id"], case=c, result_sha256=h.index["receipts"][t["id"]]["result.json"]["sha256"],
                                   pass_=r["pass"], budget_s=r["e31BudgetSeconds"], images=r["cameras"],
                                   target_sha256=r["targetSha256"], result_final_f=r["loss"],
                                   first_incumbent_s=r["firstIncumbentSeconds"], stop=r["stop"]))
    return dict(baseline=BASE, backend=BACKEND, scopes={"O-D": {"status": "blocked", "expected": 4,
                "reason": "No verified E32-C handoff with candidate rig, target, cameras, legal-domain and backend receipt"}},
                thresholds=dict(position_cm=5, relative_power=.05, direction_deg=3, cone_deg=3, color_log_ratio=.05),
                diagnostics=dict(image_marks=[4725,9450,14175], second_marks=[60,120,180,240,300],
                position_bands_cm=[5,10,20,30,60], direction_bands_deg=[2,5,10,25], primary_view=0),
                cases=cases, arms=arms, e31_reference=historical)


# Frozen before inspecting any native curvature probe. Off remains the historical
# response for its isolated view-conflict control; it is not an optimization arm.
SNAPSHOTS = {
    "high-complex": "S-long-complex-mix-p1-L0",
    "low-complex": "S-long-complex-mix-C-p2-L0",
    "independent-fixed": "S-long-independent-fixed-p1-L0",
    "classroom-L6-off": "R-L6-I-baseline",
    "success-double-spot": R["double-spot-color"],
    "success-room-mixed": R["room-color-48D"],
}


def matched_plan(args):
    """Refreeze a common native target if any historical training view is not byte-exact."""
    source_plan = read(args.output / "realized-O-R.json")
    cases, arms = {}, []
    for a in source_plan["arms"]:
        case_id = a["case"]
        repeated = list(rows(args.output / f"arms/{case_id}/e32-target-repeat.csv"))
        if not repeated or all(r["first_hash"] == r["frozen_hash"] for r in repeated):
            continue
        c = source_plan["cases"][case_id]
        key = case_id + "-live"
        cases[key] = dict(c, id=key, e32RefreezeOf=case_id, e32HistoricalTarget=c["e28Target"],
                          e28Target=digest(["E32-O:matched-recapture", c["e28Target"], c["truth"], c["scene_sha256_actual"]]))
        arms.append(trial_arm("O-R-match", cases[key], save=True))
    return dict(baseline=BASE, cases=cases, arms=arms)


def evidence_plan(args):
    """Fixed representative rigs; no extra recovery or a GT-selected incumbent."""
    cases, arms = {}, []
    sources = {name:read(args.output / f"realized-{name}.json") for name in ("O-R","O-A","O-B")}
    stems = {
        "O-A": ("OA-fixed-A0", "OA-fixed-A5", "OA-fixed-A6", "OA-color-A0", "OA-color-A5", "OA-color-A6"),
        "O-B": ("OB-point-room-32011-05", "OB-point-complex-32011-05", "OB-mixed-fixed-05", "OB-mixed-color-05"),
        "O-R": ("OR-OK20", "OR-point-color-42D", "OR-double-spot-color", "OR-room-color-48D"),
    }
    matches = args.output / "realized-O-R-match.json"
    if matches.is_file():
        live=read(matches)
        sources["O-R"]["cases"].update(live["cases"])
        stems["O-R"]=tuple(k+"-live" if k+"-live" in live["cases"] else k for k in stems["O-R"])
    for stage, ids in stems.items():
        for key in ids:
            c = sources[stage]["cases"][key]
            path = args.output / f"arms/{key}/result.json"
            if not path.is_file():
                continue
            r = read(path)
            if r.get("status") != "completed":
                continue
            eid = "OE-" + key
            cases[eid] = dict(c, id=eid, e28Fixture="", e32ReplayFinal=r["final"], e32EvidenceOf=key,
                              e32EvidenceReceipt=sha(path))
            arm = trial_arm("O-evidence", cases[eid], single=key.startswith("OB-point"))
            arms.append(dict(arm, policy="e32-evidence", e31Ledger=False, e31Seconds=0, cap=5000, e32InputAudit=False))
    return dict(baseline=BASE, cases=cases, arms=arms)


VIEW_RULE = dict(seed=POINT_SEEDS[0], distances_cm=[5,10], scenes=list(POINT),
                 max_pairs=4, trigger_f=.05**2,
                 trigger="Any registered single-view counterpart fails the physical gate at training RMS < .05",
                 mapping_scale="Keep the primary-view Signed Log scale in both arms; add views 1 and 2 only.")


def view_pair_plan(args):
    base=read(args.output/"realized-O-B.json")
    cases,arms,trigger=[],[],[]
    for scene in VIEW_RULE["scenes"]:
        for cm in VIEW_RULE["distances_cm"]:
            old=f'OB-point-{scene}-{VIEW_RULE["seed"]}-{cm:02d}'
            path=args.output/f"arms/{old}/result.json"
            r=read(path)
            if r["status"] != "completed":
                continue
            cases.append((old, base["cases"][old]))
            if not r["pass"] and r["loss"] < VIEW_RULE["trigger_f"]:
                trigger.append(old)
    selected={}
    if trigger:
        for old,c in cases:
            key=old+"-3view"
            selected[key]=dict(c,id=key,e28Fixture="",e32ViewPair=old)
            arms.append(dict(trial_arm("O-B-pair",selected[key],save=True), e32SharedScale=True))
    return dict(baseline=BASE,cases=selected,arms=arms,rule=VIEW_RULE,trigger_arms=trigger)


def curvature_plan(h):
    cases, arms = {}, []
    for role, predecessor in SNAPSHOTS.items():
        c, r = h.case(predecessor)
        case_id = f"OC-{role}"
        cases[case_id] = dict(c, id=case_id, initial=r["final"], e32Historical=predecessor,
                              e32Control=role.startswith("success-"), e32HistoricalF=r["loss"],
                              e32HistoricalImages=r["cameras"], e32HistoricalSeconds=r["optimizationSeconds"])
        arm = trial_arm("O-C2", cases[case_id])
        arms.append(dict(arm, policy="e32-curvature", e31Ledger=False, e31Seconds=0, cap=5000))
    return dict(baseline=BASE, cases=cases, arms=arms, preregistration={
        "center_repeats": 3, "stencil_scales": [.25,.5,1], "min_scales": 2, "noise_multiplier": 5,
        "noise_floor_half_f": 1e-14, "symmetry_rel_tol": .001, "min_failure_states": 2,
        "direction_control_seed": 32023,
        "trigger": "At least two distinct failure states with repeat-supported negative curvature and a legal lower native endpoint from that direction, beating best equal-camera direct control beyond 5x capture noise; independently repeat the qualifying endpoint pairs before an online run.",
    })


def point_retry(args):
    """Archive zero-optimization preflight failures and retry only the same Point inputs."""
    base=read(args.output/"realized-O-B.json")
    out=args.output.resolve()
    if not out.is_relative_to((ROOT/"tmp/e32-o").resolve()):
        raise ValueError("Point retry must remain under the isolated E32-O output root.")
    log=out/"unity-O-B-l0.log"
    messages=log.read_text(encoding="utf8",errors="replace")
    miss=[]
    for a in base["arms"]:
        key=a["id"]
        if not a.get("e32SingleView"):
            continue
        current=(out/"arms"/key).resolve()
        retired=(out/"native-preflight-attempts"/key).resolve()
        if not current.is_relative_to(out/"arms") or not retired.is_relative_to(out/"native-preflight-attempts"):
            raise ValueError(f"Invalid native trial path: {key}")
        path=current/"result.json"
        if path.is_file():
            result=read(path)
            if result["status"]=="completed":
                if (retired/"result.json").is_file():
                    miss.append(a)
                continue
            expected=f"E27 FAIL {key}: System.IO.InvalidDataException: Unknown active axis l"
            if result["status"]!="failed" or result["cameras"] or result["optimizationSeconds"] or expected not in messages:
                raise ValueError(f"Retry requires the archived zero-optimization Point preflight error: {key}")
            retired.parent.mkdir(exist_ok=True)
            current.rename(retired)
        if not (retired/"result.json").is_file():
            raise ValueError(f"Missing superseded preflight receipt: {key}")
        miss.append(a)
    return dict(baseline=BASE,cases=base["cases"],arms=miss)


def materialize(args, source, plan, stage, arms):
    out = args.output
    work = {a["case"]: plan["cases"][a["case"]] for a in arms}
    pending = {k: c for k, c in work.items() if (c.get("e28Fixture") and not (
               out / f"targets/fixtures/{k}/fixture.json").is_file()) or not (out / f'targets/{c["e28Target"]}.json').is_file()}
    if pending:
        invoke(args, stage + "-targets", pending, [], source, "e28-capture")
    good = []
    for k, c in work.items():
        if c.get("e28Fixture"):
            c = dict(c, **read(out / f"targets/fixtures/{k}/fixture.json"))
        if not c.get("e28Failure"):
            meta = read(out / f'targets/{c["e28Target"]}.json')
            c.update(initial_sha256=digest(c["initial"]), truth_sha256=digest(c["truth"]),
                     target_sha256=meta["hash"], frames_sha256=meta["framesSha256"], scale=meta["scale"])
        work[k] = c
    freeze(out / f"realized-{stage}.json", dict(cases=work, arms=arms, code=source["code"]))
    for a in arms:
        file = out / f'arms/{a["id"]}/result.json'
        if not file.is_file():
            if work[a["case"]].get("e28Failure"):
                dump(file, dict(id=a["id"], status="sampling_failed", reason=work[a["case"]]["e28Failure"]))
            else:
                good.append(a)
    if good:
        invoke(args, stage, work, good, source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "tmp/e32-o/native")
    p.add_argument("--project", type=Path, default=ROOT / "tmp/e32-o/project")
    p.add_argument("--unity", type=Path, default=Path("E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe"))
    p.add_argument("--package-cache", type=Path, default=ROOT / "tmp/e24-work/project/Library/PackageCache")
    p.add_argument("--revision", default="l0")
    p.add_argument("--stage", action="append", choices=("O-R", "O-A", "O-B", "O-C2", "O-R-match", "O-B-pair", "O-evidence", "O-B-point-retry", "O-C2-resume"))
    p.add_argument("--only")
    a = p.parse_args()
    a.output, a.project, a.unity = a.output.resolve(), a.project.resolve(), a.unity.resolve()
    h = History(a.output)
    source = setup(a, h)
    for stage in a.stage or ("O-R", "O-A", "O-B", "O-C2", "O-R-match", "O-B-pair", "O-evidence"):
        if stage in ("O-C2", "O-C2-resume"):
            plan, name = curvature_plan(h), "design-oc.json"
            if stage == "O-C2-resume":
                plan["arms"]= [a0 for a0 in plan["arms"] if not (a.output/f'arms/{a0["id"]}/result.json').is_file()]
                name="design-oc-resume.json"
        elif stage == "O-R-match":
            plan, name = matched_plan(a), "design-or-match.json"
        elif stage == "O-B-point-retry":
            plan, name = point_retry(a), "design-point-preflight-retry.json"
        elif stage == "O-B-pair":
            plan, name = view_pair_plan(a), f"design-view-pairs-{a.revision}.json"
        elif stage == "O-evidence":
            plan, name = evidence_plan(a), f"design-evidence-{a.revision}.json"
        else:
            plan, name = construct(a, h), "design.json"
        freeze(a.output / name, plan)
        declared = {"O-B-point-retry":"O-B", "O-C2-resume":"O-C2"}.get(stage,stage)
        arms = [x for x in plan["arms"] if x["stage"] == declared and (not a.only or x["id"] == a.only)]
        if arms:
            batch = f"{stage}-{a.revision}" if stage in ("O-B-pair", "O-evidence") else stage
            materialize(a, source, plan, batch if not a.only else a.only, arms)


if __name__ == "__main__":
    main()
