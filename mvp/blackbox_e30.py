"""Run the staged E30 experiments against the lossless E29 evidence store."""

import argparse
import collections
import copy
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from blackbox_e24 import ROOT, manifest as project_manifest
from blackbox_e26 import digest, dump, read, rows
from blackbox_e29 import archive_revision_source, sha
from blackbox_e29_report import restore_targets

BASE = "9ab82db6a90ebd2af7b8b178c00b1a54782c578f"
E29 = ROOT / "docs/blackbox-e29"
MIX = ("complex-mix-p1", "complex-mix-p2", "complex-mix-C-p1", "complex-mix-C-p2")
PLANES = ("complex-double-C-p2", "complex-mix-C-p2", "complex-S3-C-L2-p1", "complex-mix-p1")
VIEW_CASES = PLANES[:2]
POINT = ("OK20", "W35-2003", "color-full-911-xyziuv")
SOURCES = ("Editor/E24Jacobian.cs", "Editor/E27Study.cs", "Editor/E27Search.cs", "Editor/E27Gpu.cs", "Editor/E28Search.cs", "Editor/E28Spot.cs", "Editor/E28Targets.cs",
           "Editor/E28Fixtures.cs", "Editor/E29Reference.cs", "Editor/E25Gpu.cs", "Runtime/ImageJacobianLmTrustRegion.cs",
           "Shaders/E25AnchoredFd.compute")
SCENES = {"complex": "Assets/Scenes/UrpNativeComplexRoom.unity", "room": "Assets/Scenes/UrpNativeRoom.unity",
          "classroom": "Assets/ClassroomScale/room.bytes"}


class E29Evidence:
    def __init__(self):
        self.manifest = read(E29 / "manifest-r2.json")
        self.runs = {r["id"]: r for r in rows(E29 / "trials.csv")}
        self.target_index = read(E29 / "frozen-render-inputs-index.json")
        self.targets = self.target_index["targets"]
        self.archive = zipfile.ZipFile(E29 / "raw-parameters.zip")
        self.members = set(self.archive.namelist())
        self.arms = {a["id"]: a for a in self.manifest["arms"]}

    def result(self, ident):
        member = f"arms/{ident}/result.json"
        if member not in self.members:
            member = f'arms/{self.runs[ident]["run_id"]}/result.json'
        return json.loads(self.archive.read(member))

    def case(self, name, ident=None):
        c = self.manifest["cases"][name].copy()
        if ident is None:
            ident = next(r["id"] for r in self.runs.values() if r["case"] == name and r["stage"] == "R") if name in POINT else None
            if ident is None:
                ident = next(r["id"] for r in self.runs.values() if r["case"] == name and r["stage"] in ("R", "A", "B-baseline", "C-ladder", "C-off", "F", "G-runtime")
                             and f'arms/{r["id"]}/result.json' in self.members and self.result(r["id"]).get("initial"))
        receipt = self.result(ident)
        locked = self.targets[c["e28Target"]]
        if receipt["targetSha256"] != locked["hash"]:
            raise ValueError(f"{ident} disagrees with the E29 target index")
        return dict(c, initial=receipt["initial"], truth=receipt["truth"], target_sha256=locked["hash"],
                    frames_sha256=locked["framesSha256"], scale=locked["scale"], e28Fixture="", frozen_from=ident)

    def regression(self):
        cases, arms = {}, []
        for ident, r in self.runs.items():
            if r["stage"] != "R":
                continue
            name = r["case"]
            c = self.case(name, ident)
            if name in cases and (c["initial"] != cases[name]["initial"] or c["truth"] != cases[name]["truth"]):
                raise ValueError(f"E29 preserved separate starts under {name}")
            cases[name] = c
            arm = {k: v for k, v in self.arms[ident].items() if k not in ("reuse", "reused_e28", "gate")}
            arms.append(dict(arm, e30Historical=ident, e30HistoricalPass=r["pass"] == "True"))
        assert len(arms) == 15
        return cases, arms


def prepare(args, evidence):
    p = args.project.resolve()
    if ROOT.resolve() not in p.parents or p == (ROOT / "Light").resolve() or (p / "Temp/UnityLockfile").exists():
        raise ValueError("Use a free isolated Unity project inside the repository")
    args.output.mkdir(parents=True, exist_ok=True)
    if not (p / "ProjectSettings/ProjectVersion.txt").is_file():
        for name in ("Packages", "ProjectSettings"):
            shutil.copytree(ROOT / "Light" / name, p / name, dirs_exist_ok=True)
        for name in ("Assets/Settings", "Assets/Scenes", "Assets/ClassroomScale"):
            shutil.copytree(args.assets / name, p / name, dirs_exist_ok=True)
        # Keep the experiment build independent of the live checkout's unrelated drafts.
        archive = args.output / "e29-baseline-source.zip"
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "-o", str(archive.resolve()), BASE, "Light/Assets/LightingMvp"], check=True)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if not item.is_dir():
                    path = p / item.filename.removeprefix("Light/")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(z.read(item))
    if args.stage == "baseline":
        for name in ("Editor/E27Study.cs", "Editor/E28Targets.cs"):
            if not (args.output / "source-baseline-local.json").exists():
                shutil.copyfile(ROOT/"Light/Assets/LightingMvp"/name, p/"Assets/LightingMvp"/name)
    elif args.sync:
        src = ROOT / "Light/Assets/LightingMvp"
        dst = p / "Assets/LightingMvp"
        for name in SOURCES:
            shutil.copyfile(src / name, dst / name)
        for path in sorted((src / "Editor").glob("E30*.cs")):
            shutil.copyfile(path, dst / "Editor" / path.name)
    targets = args.output / "targets"
    if not all((targets / f"{key}.json").is_file() and (targets / f"{key}.rgb").is_file() for key in evidence.targets):
        issues = []
        restore_targets(E29, evidence.target_index, issues, targets)
        if issues:
            raise ValueError("; ".join(issues))
    return p


def stage_source(project, output, revision):
    source = project_manifest(project)
    if (room := project / SCENES["room"]).is_file():
        source[SCENES["room"]] = sha(room)
        for path in (room.parent / "UrpNativeRoom").rglob("*"):
            if path.is_file():
                source[path.relative_to(project).as_posix()] = sha(path)
    code = digest({k: v for k, v in source.items() if k.startswith("Assets/LightingMvp/") and not k.endswith(".meta")})
    receipt = dict(baseline=BASE, revision=revision, source=source, code=code)
    freeze(output / f"source-{revision}.json", receipt)
    archive_revision_source(output, receipt, project)
    return receipt


def freeze(path, data):
    if path.is_file():
        if digest(read(path)) != digest(data):
            raise ValueError(f"{path.name} differs. Record a revision before changing frozen inputs.")
    else:
        dump(path, data)


def invoke(args, tag, cases, arms, source, *, entry="e27-run", extra=(), execute="LightingMvp.Editor.NativeRecoveryExperiment.BatchRun"):
    p = args.output / f"job-{tag}.json"
    log = args.output / f"unity-{tag}.log"
    job = dict(cases=list(cases.values()), arms=arms, source_sha256=source["code"], e30LocalAssets=True)
    dump(p, job)
    inputs = args.output / "inputs"
    cmd = [str(args.unity), "-batchmode", "-force-d3d11", "-job-worker-count", "4", "-projectPath", str(args.project),
           "-executeMethod", execute, "-bbCase", entry,
           "-bbE27Job", str(p), "-bbOutput", str(args.output), "-bbE25Inputs", str(inputs),
           "-bbE28Targets", str(args.output / "targets"), "-bbE20Branch", "blackbox", "-bbE20BaseCommit", BASE,
           "-logFile", str(log), *extra]
    print(f"{tag}: {len(arms)} arms ({log})", flush=True)
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def complete(args, ident):
    p = args.output / "arms" / ident / "result.json"
    return read(p) if p.is_file() else None


def lock_cases(args, cases, arms, source, evidence):
    for name in {a["case"] for a in arms}:
        c = cases[name]
        actual = source["source"].get(SCENES[c["scene"]])
        if not actual:
            raise ValueError(f"{name} is missing its registered native scene")
        c["scene_sha256_actual"] = actual
        path = args.output / "targets" / f'{c["e28Target"]}.json'
        if "initial" in c:
            c["initial_sha256"] = digest(c["initial"])
            c["truth_sha256"] = digest(c["truth"])
        if path.is_file():
            target = read(path)
            c.update(target_sha256=target["hash"], frames_sha256=target["framesSha256"], scale=target["scale"])
            if c["e28Target"] in evidence.targets and target != evidence.targets[c["e28Target"]]:
                raise ValueError(f"Archived metadata changed: {name}")


def run_stage(args, stage, cases, arms, source, evidence, *, checkpoints=False):
    lock_cases(args, cases, arms, source, evidence)
    spec = dict(stage=stage, baseline=BASE, source=source["revision"], code=source["code"], cases=copy.deepcopy(cases), arms=arms)
    plan_path = args.output / f"manifest-{stage}.json"
    # Inputs captured for this phase retain their pre-capture recipes in the manifest.
    if plan_path.is_file():
        prior = read(plan_path)
        for key, old in prior["cases"].items():
            for field in ("target_sha256", "frames_sha256", "scale"):
                if field not in old:
                    spec["cases"][key].pop(field, None)
    freeze(plan_path, spec)
    pending = [a for a in arms if complete(args, a["id"]) is None]
    if not pending:
        return
    shared = {key: cases[key] for key in dict.fromkeys(a["case"] for a in pending)}
    if new := {key: c for key, c in shared.items() if not (args.output/"targets"/(
                f"fixtures/{key}/fixture.json" if c.get("e28Fixture") else f'{c["e28Target"]}.json')).is_file()}:
        invoke(args, stage+"-targets", new, [], source, entry="e28-capture")
    shared = materialized_cases(args, shared)
    runnable = []
    for a in pending:
        c = shared[a["case"]]
        if c.get("e28Failure"):
            dump(args.output/"arms"/a["id"]/"result.json", dict(id=a["id"], stage=stage, case=a["case"],
                 status="sampling_failed", reason=c["e28Failure"], sourceSha256=source["code"], cap=a["cap"], cameras=0))
        else:
            runnable.append(a)
    pending = runnable
    if checkpoints:
        cold = [a for a in pending if not (args.output/"arms"/a["id"]/"checkpoint-v2.state").is_file()]
        if cold:
            invoke(args, stage, shared, cold, source)
        resume = [dict(a,e29Resume=True) for a in pending if complete(args,a["id"]) is None and (args.output/"arms"/a["id"]/"checkpoint-v2.state").is_file()]
        if resume:
            invoke(args, stage+"-cross-process", shared, resume, source)
    elif pending:
        invoke(args, stage, shared, pending, source)
    receipts = [(a["id"], complete(args, a["id"])) for a in arms]
    summary = collections.Counter(r.get("status","missing") if r else "missing" for _,r in receipts)
    print(f"{stage}: {dict(summary)}", flush=True)
    broken = [ident for ident,r in receipts if not r or r["status"] not in ("completed", "sampling_failed") and
              not (stage == "G1-native" and r.get("stop") in ("fixed_gpu_parity", "spot_api_and_jacobian"))]
    if broken:
        raise RuntimeError(f"{stage} has incomplete execution receipts: {broken}")


def materialized_cases(args, cases):
    result = {}
    for name, original in cases.items():
        c = original.copy()
        fixture = args.output/"targets"/"fixtures"/name/"fixture.json"
        if fixture.is_file():
            actual = read(fixture)
            for field in ("initial", "truth", "e28Failure", "e28Distances", "e28Rejected"):
                if field in actual:
                    c[field] = actual[field]
        meta_path = args.output/"targets"/f'{c["e28Target"]}.json'
        if meta_path.is_file():
            meta = read(meta_path)
            c.update(target_sha256=meta["hash"], frames_sha256=meta["framesSha256"], scale=meta["scale"])
        if c.get("initial"):
            c.update(initial_sha256=digest(c["initial"]), truth_sha256=digest(c["truth"]))
        result[name] = c
    return result


def baseline(args, evidence):
    p = args.output / "source-baseline-local.json"
    source = read(p) if p.is_file() else stage_source(args.project, args.output, "baseline-local")
    cases, arms = evidence.regression()
    audits = [dict(id=f"R-target-{name}", stage="R-target", case=name, method="C3", cap=4725, e28=True,
                   policy="e29-replay-target") for name,_ in cases.items()]
    run_stage(args, "R-target", cases, audits, source, evidence)
    local = {k: local_target(v, source) for k,v in cases.items()}
    run_stage(args, "R", local, arms, source, evidence)


def local_target(case, source):
    c = case.copy()
    actual = source["source"][SCENES[c["scene"]]]
    if c.get("scene_sha256") != actual:
        key = c["e28Target"]
        c["e28Target"] = digest(["E30 local matched GT", key, actual])
        c["historical_target_id"] = key
        for field in ("target_sha256", "frames_sha256", "scale"):
            c.pop(field, None)
    return c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("baseline","develop","report"))
    p.add_argument("--output", type=Path, default=ROOT/"results/e30")
    p.add_argument("--project", type=Path, default=ROOT/"results/e30-work/project")
    p.add_argument("--assets",type=Path,default=ROOT/"results/e21-work/project")
    p.add_argument("--unity",type=Path,default=ROOT/"results/e17-work/Unity-2022.3.62f3c1/Editor/Unity.exe")
    p.add_argument("--sync",action="store_true")
    p.add_argument("--lane", default="all")
    p.add_argument("--revision", default="r2")
    args=p.parse_args()
    for name in ("project","output","assets","unity"):
        setattr(args,name,getattr(args,name).resolve())
    evidence=E29Evidence()
    if args.stage == "report":
        from blackbox_e30_report import export
        export(args.output,ROOT/"docs/blackbox-e30",evidence,args.project)
    else:
        prepare(args,evidence)
        if args.stage == "baseline":
            baseline(args,evidence)
        else:
            from blackbox_e30_protocol import run
            run(args,evidence)


if __name__ == "__main__":
    main()
