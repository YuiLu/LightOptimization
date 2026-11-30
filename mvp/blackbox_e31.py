"""Freeze and run E31 on an isolated Unity project, preserving E30 inputs."""

import argparse
import collections
import csv
import functools
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from blackbox_e24 import ROOT, manifest as project_manifest
from blackbox_e26 import digest, dump, read, rows
from blackbox_e29 import archive_revision_source, sha, subset
from blackbox_e29_report import decode_target
from blackbox_e30 import E29Evidence, SCENES, complete, freeze, materialized_cases
from blackbox_e31_plan import (BASE, B_CASES, INDEP, MIX, SPOT, addendum, design, equal_cost_view_restarts,
                              fixed_work_timing, ident, snapshot_audits, view_snapshot_audits)


E30 = ROOT / "docs/blackbox-e30"
E30_LOCAL = ROOT / "results/e30"
PRIORITY = ("S-long", "S-cma", "S-stop")
PIPELINE = (*PRIORITY, "G1-coordinate", "G1-timing", "G1-fixed-work", "G1-B2-numeric", "A-fixed", "A-fixed-snapshots", "B-fixed", "A-dynamic", "B-online",
            "B-independent", "B-combined", "A-snapshot", "A-fresh-hot", "A-fresh-cold", "A-order",
            "C-off", "C-local-audit", "C-branch", "C-oracle-spot", "C-off-view", "C-ladder", "C-joint",
            "C-independent-cma", "D-envelope", "D-confirm", "D-point", "U5-online", "U5-branches", "U5-branch-audit", "U5-cost-restart",
            "U6-cache", "U6-positive", "U7-visual", "U8-parity", "U8-timing", "U1-replay", "G2-switch", "G2-method")
FEATURES = {"dynamic-chart", "damping", "chart-switch", "view-branches", "selection", "response-cache",
            "gpu-gram", "gpu-gram-pass", "controller-checkpoint", "historical-proof"}
CORE = ("Editor/E27Study.cs", "Editor/E27Search.cs", "Editor/E28Search.cs",
        "Runtime/ImageJacobianLmTrustRegion.cs")
FEATURE_FILES = {
    "dynamic-chart": ("Editor/E28Spot.cs", "Editor/E30Geometry.cs"),
    "damping": ("Runtime/ImageJacobianLm.cs",),
    "fixtures": ("Editor/E28Fixtures.cs",),
    "controller-checkpoint": ("Editor/E29Checkpoint.cs",),
    "response-cache": ("Editor/E24Jacobian.cs",),
    "gpu-gram": ("Shaders/E31Normal.compute",),
}
RUNNABLE_STOPS = {"fixed_gpu_parity", "spot_api_and_jacobian"}


class UnityCompileError(RuntimeError):
    pass


class E30Evidence:
    def __init__(self):
        self.index = read(E30 / "evidence-index.json")
        self.records = self.index["records"]
        self.targets = self.index["targets"]
        self.manifests = {p.stem.removeprefix("manifest-"): read(p) for p in E30.glob("manifest-*.json")}
        self.native = self.member_index("native")
        self.inputs = self.member_index("inputs")

    def member_index(self, kind):
        return {member: path for path, entry in self.index[kind].items() for member in entry["members"]}

    def archive(self, index, member):
        with zipfile.ZipFile(E30 / index[member]) as z:
            return z.read(member)

    def native_bytes(self, ident, name):
        entry = self.records[ident]["members"][name]
        path = E30_LOCAL / entry["member"]
        payload = path.read_bytes() if path.is_file() else self.archive(self.native, entry["member"])
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            payload = self.archive(self.native, entry["member"])
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"{ident}/{name} differs from archived evidence")
        return payload

    @functools.lru_cache(maxsize=None)
    def result(self, ident):
        return json.loads(self.native_bytes(ident, "result.json"))

    def case(self, ident, name):
        reference = self.records[ident]
        c = self.manifests[reference["stage"]]["cases"][reference["case"]].copy()
        result = self.result(ident)
        target = self.targets[reference["target"]]
        if result["targetSha256"] != target["hash"] or c["e28Target"] != target["id"]:
            raise ValueError(f"{ident} E30 target manifest and native receipt disagree")
        return dict(c, id=name, e28Fixture="", initial=result["initial"], truth=result["truth"],
                    e31HistoricalReceipt=ident, target_sha256=target["hash"],
                    frames_sha256=target["framesSha256"], scale=target["scale"])

    @functools.lru_cache(maxsize=None)
    def install_target(self, key, output):
        target = self.targets[key]
        dest = output / "targets"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"{key}.rgb"
        if not path.is_file():
            original = E30_LOCAL / "targets" / path.name
            pending = path.with_suffix(".pending")
            if original.is_file() and sha(original) == target["framesSha256"]:
                try:
                    os.link(original, pending)
                except OSError:
                    shutil.copyfile(original, pending)
            else:
                payload = self.archive(self.inputs, f"targets/{key}.rgb.xor32shuffle")
                pending.write_bytes(decode_target(payload))
            if sha(pending) != target["framesSha256"]:
                raise ValueError(f"E30 decoded HDR frames differ for {key}")
            pending.replace(path)
        elif sha(path) != target["framesSha256"]:
            raise ValueError(f"Frozen E31 HDR frames differ for {key}")
        freeze(dest / f"{key}.json", target)


def prepare(args, evidence):
    p = args.project
    if ROOT.resolve() not in p.parents or p == (ROOT / "Light").resolve() or (p / "Temp/UnityLockfile").exists():
        raise ValueError("E31 needs an unlocked, isolated project inside the repository")
    args.output.mkdir(parents=True, exist_ok=True)
    sentinel = p / ".e31-frozen-inputs"
    if not sentinel.exists():
        cached_assets = all((args.assets / path).is_file() for path in SCENES.values())
        if cached_assets:
            for name in ("Assets", "Packages", "ProjectSettings", "Library/PackageCache"):
                if (args.assets / name).is_dir():
                    ignore = shutil.ignore_patterns("LightingMvp") if name == "Assets" else None
                    shutil.copytree(args.assets / name, p / name, dirs_exist_ok=True, ignore=ignore)
        else:
            restore_assets(p, evidence)
            for name in ("Packages", "ProjectSettings"):
                shutil.copytree(ROOT / "Light" / name, p / name, dirs_exist_ok=True)
        archive = args.output / "e30-baseline-git-source.zip"
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "-o", str(archive), BASE,
                        "Light/Assets/LightingMvp"], check=True)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if not item.is_dir():
                    dest = p / item.filename.removeprefix("Light/")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(item))
        exact = read(E30 / "source-r5.json")
        with zipfile.ZipFile(E30 / "native-source-r5.zip") as z:
            for path in z.namelist():
                payload = z.read(path)
                if hashlib.sha256(payload).hexdigest() != exact["source"][path]:
                    raise ValueError(f"E30 native source digest mismatch: {path}")
                (p / path).write_bytes(payload)
        sentinel.write_text(BASE, encoding="ascii")
    if args.sync:
        src = ROOT / "Light/Assets/LightingMvp"
        common = set(CORE)
        for files in FEATURE_FILES.values():
            common.update(name for name in files if (src / name).is_file())
        for file in sorted(common):
            shutil.copyfile(src / file, p / "Assets/LightingMvp" / file)
        for file in sorted((src / "Editor").glob("E31*.cs")):
            shutil.copyfile(file, p / "Assets/LightingMvp/Editor" / file.name)
        for file in sorted((src / "Runtime").glob("E31*.cs")):
            shutil.copyfile(file, p / "Assets/LightingMvp/Runtime" / file.name)
    # Keep frozen extra views at their original content identities for U5.
    observation = args.output / "observations"
    observation.mkdir(exist_ok=True)
    for member in evidence.inputs:
        if not member.startswith("observations/") or not member.endswith(".sha256"):
            continue
        checksum = evidence.archive(evidence.inputs, member)
        expected = checksum.decode("ascii").strip()
        suffix = Path(member).stem + ".rgb"
        file = observation / suffix
        if not file.exists():
            original = E30_LOCAL / "observations" / suffix
            if original.is_file() and sha(original) == expected:
                try:
                    os.link(original, file)
                except OSError:
                    shutil.copyfile(original, file)
            else:
                file.write_bytes(decode_target(evidence.archive(evidence.inputs, f"observations/{suffix}.xor32shuffle")))
        if sha(file) != expected:
            raise ValueError(f"E30 frozen observation frames differ for {suffix}")
        receipt = file.with_suffix(".sha256")
        if receipt.is_file():
            if receipt.read_text(encoding="ascii").strip() != expected:
                raise ValueError(f"E30 observation receipt changed for {suffix}")
        else:
            receipt.write_bytes(checksum)
    if (args.output / f"source-{args.revision}.json").is_file():
        # Ignore generated .meta files when confirming an already frozen executable revision.
        old = read(args.output / f"source-{args.revision}.json")
        for path, expected in old["source"].items():
            if not path.endswith(".meta") and sha(p / path) != expected:
                raise ValueError(f"{args.revision} source drifted at {path}; use a new revision")
        return old
    source = project_manifest(p)
    room = p / SCENES["room"]
    for path in [room, *(room.parent / "UrpNativeRoom").rglob("*")]:
        if path.is_file():
            source[path.relative_to(p).as_posix()] = sha(path)
    old_source = read(E30 / "source-r5.json")["source"]
    if any(source[file] != old_source[file] for file in SCENES.values()):
        raise ValueError("E31 project scene assets do not match E30")
    code = digest({k: v for k, v in source.items() if k.startswith("Assets/LightingMvp/") and not k.endswith(".meta")})
    receipt = dict(baseline=BASE, revision=args.revision, source=source, code=code)
    freeze(args.output / f"source-{args.revision}.json", receipt)
    archive_revision_source(args.output, receipt, p)
    return receipt


def restore_assets(project, evidence):
    for filename, entry in evidence.index["assets"].items():
        path = E30 / filename
        if sha(path) != entry["sha256"]:
            raise ValueError(f"E30 scene archive changed: {filename}")
        with zipfile.ZipFile(path) as z:
            for member in entry["members"]:
                _, expected, file = member.split("/", 2)
                destination = (project / file).resolve()
                if project not in destination.parents or not file.startswith("Assets/"):
                    raise ValueError(f"Invalid archived asset path {file}")
                payload = z.read(member)
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError(f"Archived native asset differs at {file}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)


def invoke(args, tag, cases, arms, source, entry="e27-run"):
    base = f"{tag}-{source['revision']}"
    tag = base
    attempt = 1
    while (args.output / f"unity-{tag}.log").is_file():
        attempt += 1
        tag = f"{base}-{attempt}"
    job = args.output / f"job-{tag}.json"
    log = args.output / f"unity-{tag}.log"
    dump(job, dict(cases=list(cases.values()), arms=arms, source_sha256=source["code"], e30LocalAssets=True))
    cmd = [str(args.unity), "-batchmode", "-force-d3d11", "-job-worker-count", "4",
           "-projectPath", str(args.project), "-executeMethod", "LightingMvp.Editor.NativeRecoveryExperiment.BatchRun",
           "-bbCase", entry, "-bbE27Job", str(job), "-bbOutput", str(args.output),
           "-bbE25Inputs", str(args.output / "inputs"), "-bbE28Targets", str(args.output / "targets"),
           "-bbE20Branch", "blackbox", "-bbE20BaseCommit", BASE, "-logFile", str(log)]
    print(f"{tag}: {len(arms)} native arms  {log}", flush=True)
    start = time.monotonic()
    process = subprocess.run(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    dump(args.output / f"process-{tag}.json", dict(return_code=process.returncode, wall_seconds=time.monotonic() - start))
    if process.returncode and log.is_file():
        with log.open(encoding="utf-8", errors="replace") as f:
            if any("error CS" in line or "Scripts have compiler errors" in line for line in f):
                raise UnityCompileError(f"Unity compilation failed. See {log}")
    process.check_returncode()


@functools.lru_cache(maxsize=1)
def e29():
    return E29Evidence()


def historical_case(args, evidence, name, parent, source):
    old_label = name.removeprefix("u1-")
    path = ROOT / "docs/blackbox-e28"
    old_manifest = read(path / "experiment-manifest.json")
    old_cases = {c["id"]: c for c in old_manifest["cases"]}
    baseline = f"R-{parent}-baseline" if parent not in ("C13", "C16") else f"A-{parent}-A0"
    old = e29().case(parent, baseline)
    if baseline in evidence.records:
        c = evidence.case(baseline, name)
        if c["initial"] != old["initial"] or c["truth"] != old["truth"]:
            raise ValueError(f"{name} E30 local controls do not preserve the historical lighting state")
    else:
        c = dict(old, id=name, e28Fixture="", e31HistoricalReceipt=baseline)
        c["e28Target"] = digest(["E31-U1-matched", old["e28Target"], source["source"][SCENES[c["scene"]]]])
        for field in ("target_sha256", "frames_sha256", "scale"):
            c.pop(field, None)
    with zipfile.ZipFile(path / "raw-parameters.zip") as z:
        checkpoints = [m for m in z.namelist() if m.endswith(".state")]
    nearby = [m for m in e29().members if m.endswith(".state") and parent in m]
    rec = dict(old_arm=old_label, old_case_target=old_cases[old_label]["e28Target"],
               old_case_initial_sha256=digest(old_cases[old_label]["initial"]),
               e28_archive_sha256=sha(path / "raw-parameters.zip"), e28_state_members=sorted(checkpoints),
               e29_nearby_state_members=sorted(nearby), archived_prefix_receipt=baseline,
               historical_exact=False, matched_local_target=c["e28Target"], historical_target=old["e28Target"],
               witness="E28 archive contains no serialized trust boundary; any E29 state is from a distinct local experiment and target environment.")
    folder = args.output / "provenance"
    folder.mkdir(exist_ok=True)
    freeze(folder / f"{name}.json", rec)
    return c


def resolve_case(args, evidence, plan, name, source):
    spec = plan["cases"][name]
    kind = spec["kind"]
    if kind == "e30":
        c = evidence.case(spec["receipt"], name)
    elif kind == "historical":
        c = historical_case(args, evidence, name, spec["parent"], source)
    else:
        parent = resolve_case(args, evidence, plan, spec["parent"], source)
        c = dict(parent, id=name, e31CaseRecipe=spec)
        if kind == "snapshot":
            ident = spec["receipt"]
            receipt = evidence.result(ident) if ident in evidence.records else complete(args, ident)
            if receipt is None or receipt.get("status") != "completed":
                raise ValueError(f"{name} requires completed state {ident}")
            c.update(initial=receipt["final"], e31HistoricalReceipt=ident)
            if spec["charge"]:
                c.update(e31PrefixImages=receipt["cameras"], e31PrefixSeconds=receipt["optimizationSeconds"],
                         e31PrefixModels=receipt["models"])
        elif kind == "weak":
            payload = evidence.native_bytes(spec["receipt"], "observation-weak-scan.csv")
            states = [r for r in csv.DictReader(payload.decode("utf-8-sig").splitlines()) if r["group"] == "5"
                      and r["legal"] == "1" and float(r["multiple"]) == spec["multiple"]]
            c.update(initial=[float(x) for x in min(states, key=lambda r: int(r["mode"]))["theta"].split(";")],
                     e31HistoricalReceipt=spec["receipt"])
        elif kind == "subset":
            c = subset(c, name, spec["active"])
        elif kind == "near-start":
            c["initial"] = [g + spec["fraction"] * (x - g) for x, g in zip(c["initial"], c["truth"], strict=True)]
        elif kind == "shared-prefix":
            receipt = read(args.output / "arms" / spec["receipt"] / "shared-prefix.json")
            c.update(initial=receipt["theta"], e31PrefixImages=receipt["cameras"],
                     e31PrefixSeconds=receipt["seconds"], e31HistoricalReceipt=spec["receipt"],
                     e31PrefixModels=receipt["models"], e31CheckpointSha256=receipt["checkpointSha256"])
        elif kind in ("start", "fixture", "neutral"):
            c.update(e28Fixture={"start":"e31-existing", "fixture":"independent", "neutral":"e31-neutral"}[kind])
            if kind != "neutral":
                c.update(e28InputSeed=spec["seed"], e28Distance=spec["distance"], e28PerturbDegrees=spec["angle"])
            if kind == "fixture":
                c.update(scene=spec["scene"], e28GtSeed=spec["gt_seed"])
                c["e28Target"] = digest(["E31-matched", name.rsplit("-", 1)[0], c["scene"], c["e28GtSeed"],
                                         source["source"][SCENES[c["scene"]]], c["e28Colors"]])
                for field in ("target_sha256", "frames_sha256", "scale"):
                    c.pop(field, None)
        else:
            raise ValueError(f"Unexpected case recipe {kind}")
    c["scene_sha256_actual"] = source["source"][SCENES[c["scene"]]]
    if c["e28Target"] in evidence.targets:
        evidence.install_target(c["e28Target"], args.output)
    if c.get("initial") is not None:
        c.update(initial_sha256=digest(c["initial"]), truth_sha256=digest(c["truth"]))
    return c


def lock_plan(args, evidence):
    args.output.mkdir(parents=True, exist_ok=True)
    plan = design(evidence)
    requirement = args.requirements
    existing = args.output / "manifest-design.json"
    published = ROOT / "docs/blackbox-e31/manifest-design.json"
    prior = next((read(p) for p in (existing, published) if p.is_file()), None)
    if requirement.is_file():
        plan["requirements_sha256"] = sha(requirement)
    elif prior is not None:
        plan["requirements_sha256"] = prior["requirements_sha256"]
    else:
        raise ValueError("E31 v2 requirements file is unavailable and no preregistered plan was found")
    index_path = E30 / "evidence-index.json"
    plan["e30_evidence_sha256"] = sha(index_path)
    if prior is not None:
        lf = index_path.read_bytes().replace(b"\r\n", b"\n")
        variants = {hashlib.sha256(v).hexdigest() for v in (lf, lf.replace(b"\n", b"\r\n"))}
        if prior["e30_evidence_sha256"] in variants:
            plan["e30_evidence_sha256"] = prior["e30_evidence_sha256"]
    freeze(existing, plan)
    extra = addendum(plan, evidence)
    extra["parent_sha256"] = sha(args.output / "manifest-design.json")
    freeze(args.output / "manifest-addendum-r1.json", extra)
    sphere = "C-long-complex-mix-C-p2-L0"
    correction = dict(parent_sha256=extra["parent_sha256"],
                      reason="A2 uses the archived spherical natural terminal state. The earlier 4,470-image sphere state remains the short control and the reference for a new paired hot boundary.",
                      cases={"historical-sphere": dict(plan["cases"]["historical-sphere"], receipt=sphere)},
                      historical=[dict(requirement="A2/R", receipt=sphere, use="natural_terminal_snapshot")])
    freeze(args.output / "manifest-addendum-r2.json", correction)
    freeze(args.output / "manifest-addendum-r3.json", dict(parent_sha256=extra["parent_sha256"],
           reason="A3 treats each actual timed or short order prefix as a single shared observation. Its switch and same-chart cold restart both use that physical state, with one real prefix charge in each comparison."))
    timing = fixed_work_timing(plan, evidence)
    timing["parent_sha256"] = extra["parent_sha256"]
    freeze(args.output / "manifest-addendum-r4.json", timing)
    snapshots = snapshot_audits(dict(plan, cases=plan["cases"] | correction["cases"]), evidence)
    snapshots["parent_sha256"] = extra["parent_sha256"]
    freeze(args.output / "manifest-addendum-r5.json", snapshots)
    view_audits = view_snapshot_audits(plan, evidence)
    view_audits["parent_sha256"] = extra["parent_sha256"]
    freeze(args.output / "manifest-addendum-r6.json", view_audits)
    view_cost = equal_cost_view_restarts(plan, evidence)
    view_cost["parent_sha256"] = extra["parent_sha256"]
    freeze(args.output / "manifest-addendum-r7.json", view_cost)
    return dict(plan, cases=plan["cases"] | extra["cases"] | correction["cases"] | timing["cases"],
                historical=plan["historical"] + correction["historical"],
                arms=[dict(a, **extra["amendments"].get(a["id"], {})) for a in plan["arms"]] + extra["arms"] + timing["arms"]
                + snapshots["arms"] + view_audits["arms"] + view_cost["arms"])


def freeze_selection(args):
    path = args.output / "locked-selection.json"
    if path.is_file():
        return read(path)
    base = {k: complete(args, ident("S-long", k, "L0")) for k in (*MIX, *SPOT, *INDEP)}
    candidates = {
        "B2": {k: complete(args, ident("B-independent" if k in INDEP else "B-online", k, "B2"))
               for k in (*B_CASES, *INDEP)},
        "L0.5": {k: complete(args, ident("S-long", k, "L0.5")) for k in (*MIX, *SPOT)},
        "L2": {k: complete(args, ident("S-long", k, "L2")) for k in (*MIX, *SPOT)},
        "dynamic": {k: complete(args, ident("A-dynamic", k, "long")) for k in B_CASES},
        "diag": {k: complete(args, ident("B-online", k, "B-diag")) for k in B_CASES},
    }
    def passed(r):
        return r is not None and r["status"] == "completed" and r.get("pass") is True

    need = [k for k, r in base.items() if r is None or r["status"] != "completed"]
    need += [f"{name}/{k}" for name, batch in candidates.items() for k, r in batch.items()
             if r is None or r["status"] != "completed"]
    if need:
        raise ValueError("Method selection evidence incomplete: " + ", ".join(need))
    records = {}
    for name, batch in candidates.items():
        new = [k for k in INDEP if passed(batch.get(k)) and not passed(base[k])]
        preserved = all(passed(batch[k]) for k in SPOT if passed(base[k]))
        losses = [k for k in INDEP if passed(base[k]) and not passed(batch.get(k))]
        records[name] = dict(spot_controls_preserved=preserved, independent_new=new, independent_regressions=losses,
                             missing_independent=[k for k in INDEP if k not in batch],
                             original_new=[k for k in MIX if passed(batch.get(k)) and not passed(base[k])],
                             evidence={k: dict(id=r["id"], passed=r["pass"], loss=r["loss"]) for k, r in batch.items()})
    qualifies = [name for name, r in records.items() if r["spot_controls_preserved"] and r["independent_new"]
                 and not r["independent_regressions"] and not r["missing_independent"]]
    selected = max(qualifies, key=lambda name: (len(records[name]["independent_new"]),
                                                len(records[name]["original_new"]),
                                                -max(r["loss"] for r in records[name]["evidence"].values()))) if qualifies else "L0"
    decision = dict(selected=selected, frozen_before=["D-envelope", "D-confirm"], candidates=records,
                    base={k: dict(id=r["id"], passed=r["pass"], loss=r["loss"]) for k, r in base.items()})
    freeze(path, decision)
    return decision


def apply_selection(args, arms, aliases):
    if not any(a.get("selection") for a in arms):
        return arms
    selected = freeze_selection(args)["selected"]
    selected_config = {
        "B2": dict(e31Damping="B2"), "dynamic": dict(e31Chart="dynamic"),
        "diag": dict(e31Damping="diag"), "L0.5": dict(e30Distance=.5), "L2": dict(e30Distance=2),
    }.get(selected, {})
    out = []
    for a in arms:
        choice = a.get("selection")
        if not choice:
            out.append(a)
        elif selected != "L0":
            out.append(dict(a, **selected_config))
        elif choice == "ladder":
            out.append(dict(a, e30Distance=2, e31SelectionResolved="L2_fallback"))
        else:
            stage = a["stage"]
            target = (ident("S-cma", a["case"], f's{a["seed"]}') if a["policy"] == "e29-cma" else
                      ident("S-long", a["case"], "L0")) if stage == "C-joint" else ident(stage, a["case"], "L0")
            aliases[a["id"]] = dict(native_arm=target, reason="selected method equals the frozen sphere control")
    freeze(args.output / f"aliases-{arms[0]['stage']}.json", aliases)
    return out


def gram_gate(args, plan):
    references = []
    for a in plan["arms"]:
        if a["stage"] != "U8-parity":
            continue
        p = args.output / "arms" / a["id"] / "gpu-gram-parity.csv"
        fixed = rows(p) if p.is_file() else []
        references.append(dict(id=a["id"], pass_numeric=len(fixed) == 1 and fixed[0]["pass"] == "1",
                               dimensions=int(fixed[0]["dimensions"]) if fixed else 0, present=bool(fixed)))
    if not all(r["present"] for r in references):
        raise ValueError("Fixed-input GPU Gram receipts are still missing")
    dimensions = collections.Counter(r["dimensions"] for r in references)
    decision = dict(gate="gpu_gram_numeric", passed=dimensions == {28: 2, 42: 2, 48: 2} and all(r["pass_numeric"] for r in references),
                    fixed=references)
    freeze(args.output / "gate-gpu-gram.json", decision)
    return decision["passed"]


def run_stage(args, plan, source, evidence, stage, arms, partition=""):
    same_chart = stage == "A-order" and partition == "same-chart"
    if stage == "A-order" and not partition:
        changes = [a for a in arms if a["e31NextDistance"] != a["e30Distance"]]
        repeats = [a for a in arms if a["e31NextDistance"] == a["e30Distance"]]
        if changes:
            run_stage(args, plan, source, evidence, stage, changes, partition="switch")
        if repeats:
            run_stage(args, plan, source, evidence, stage, repeats, partition="same-chart")
        return
    if stage == "S-long":
        arms.sort(key=lambda a: (not a.get("historical") or evidence.result(a["historical"])["stop"] != "budget"))
    aliases = {}
    arms = apply_selection(args, arms, aliases)
    if stage == "U8-timing" and not gram_gate(args, plan):
        raise ValueError("blocked_numeric: fixed-input GPU Gram gate did not pass")
    if not arms:
        return
    if stage == "U5-cost-restart":
        matching = []
        for a in arms:
            receipts = [complete(args, k) for k in a["e31MatchImageCosts"]]
            if any(not r or r["status"] != "completed" for r in receipts):
                raise ValueError(f"{a['id']} needs all three completed branch receipts")
            cap = sum(r["cameras"] for r in receipts)
            if not 0 < cap <= a["cap"]:
                raise ValueError(f"{a['id']} has an invalid measured branch cost {cap}")
            matching.append(dict(a, cap=cap))
        arms = matching
    if args.retry_failed:
        for a in arms:
            old = complete(args, a["id"])
            if not old or old["status"] not in ("failed", "incomplete", "not_run") or old.get("stop") in RUNNABLE_STOPS:
                continue
            active = args.output / "arms" / a["id"]
            history = args.output / "superseded" / source["revision"] / a["id"]
            if history.exists():
                raise ValueError(f"Retry archive already exists for {a['id']} in {source['revision']}")
            history.parent.mkdir(parents=True, exist_ok=True)
            active.rename(history)
    if all((complete(args, a["id"]) or {}).get("status") == "completed" for a in arms):
        return
    cases = {name: resolve_case(args, evidence, plan, name, source) for name in dict.fromkeys(a["case"] for a in arms)}
    if same_chart:
        forked = {}
        variants = []
        for a in arms:
            start = a["e30Distance"]
            end = 0 if start else .5
            label = f'{start:g}-to-{end:g}' + ("-short" if not a["e31Seconds"] else "")
            shared = ident(stage, a["case"], label)
            path = args.output / "arms" / shared / "order-prefix.json"
            if not path.is_file():
                raise ValueError(f"Required shared A3 prefix is missing: {shared}")
            state = read(path)
            name = a["id"] + "-fork"
            forked[name] = dict(cases[a["case"]], id=name, initial=state["theta"], initial_sha256=digest(state["theta"]),
                                e31HistoricalReceipt=shared, e31PrefixImages=state["cameras"], e31PrefixSeconds=state["seconds"],
                                e31PrefixModels=state["models"], e31SharedPrefixSha256=sha(path))
            variants.append(dict(a, case=name, e31OriginalCase=a["case"], e31ActualPrefix=shared, e31CumulativeCap=a["cap"],
                                 cap=a["cap"] - state["cameras"], e31PrefixF=state["loss"], e31SharesIncumbent=True,
                                 policy="e31-shared-restart"))
        cases, arms = forked, variants
    configured = [dict(a, e31PrefixImages=cases[a["case"]].get("e31PrefixImages", 0),
                       e31PrefixSeconds=cases[a["case"]].get("e31PrefixSeconds", 0),
                       e31PrefixModels=cases[a["case"]].get("e31PrefixModels", 0)) for a in arms]
    manifest = dict(stage=stage, baseline=BASE, source=source["revision"], code=source["code"], cases=cases, arms=configured)
    suffix = (f"-{partition}" if partition else "") + (f"-only-{args.only}" if args.only else "")
    path = args.output / f"manifest-{stage}-{source['revision']}{suffix}.json"
    freeze(path, manifest)
    pending = [a for a in configured if not complete(args, a["id"])]
    if pending:
        needed = {a["case"] for a in pending}
        work = {k: c for k, c in cases.items() if k in needed}
        uncaptured = {k: c for k, c in work.items() if not (args.output / "targets" / (
                      f"fixtures/{k}/fixture.json" if c.get("e28Fixture") else f'{c["e28Target"]}.json')).is_file()}
        if uncaptured:
            invoke(args, stage + "-targets", uncaptured, [], source, entry="e28-capture")
        realized = materialized_cases(args, cases)
        work = {k: realized[k] for k in needed}
        runnable = []
        for arm in pending:
            c = work[arm["case"]]
            if c.get("e28Failure"):
                dest = args.output / "arms" / arm["id"]
                dest.mkdir(parents=True, exist_ok=True)
                dump(dest / "result.json",
                     dict(id=arm["id"], stage=stage, case=c["id"], status="sampling_failed", reason=c["e28Failure"],
                          sourceSha256=source["code"], cap=arm["cap"], cameras=0))
            else:
                runnable.append(arm)
        if runnable:
            freeze(args.output / f"manifest-{stage}-{source['revision']}{suffix}-realized.json", dict(cases=realized))
            resumed = [a for a in runnable if (args.output / "arms" / a["id"] / "checkpoint-v2.state").is_file()]
            cold = [a for a in runnable if a not in resumed]
            if cold:
                invoke(args, stage + (f"-{partition}" if partition else ""), work, cold, source)
            resumed = [dict(a, e29Resume=True) for a in runnable if not complete(args, a["id"]) and
                       (args.output / "arms" / a["id"] / "checkpoint-v2.state").is_file()]
            if resumed:
                invoke(args, stage + "-resumed", work, resumed, source)
    statuses = collections.Counter()
    broken = []
    for arm in configured:
        receipt = complete(args, arm["id"]) or {}
        status = receipt.get("status", "missing")
        statuses[status] += 1
        if status not in ("completed", "sampling_failed", "checkpoint_saved") and receipt.get("stop") not in RUNNABLE_STOPS:
            broken.append((arm["id"], status, receipt.get("stop")))
    print(f"{stage}: {dict(statuses)}", flush=True)
    if broken:
        raise RuntimeError(f"Incomplete native receipts: {broken}")


def capture_fixtures(args, evidence, plan, source):
    names = [k for k, v in plan["cases"].items() if v["kind"] in ("start", "fixture", "neutral")]
    cases = {k: resolve_case(args, evidence, plan, k, source) for k in names}
    path = args.output / f"manifest-D-frozen-recipes-{source['revision']}.json"
    freeze(path, dict(source=source["revision"], cases=cases))
    target_root = args.output / "targets"
    pending = {k: c for k, c in cases.items() if not (target_root / "fixtures" / k / "fixture.json").is_file()}
    if pending:
        invoke(args, "D-freeze", pending, [], source, entry="e28-capture")
    realized = materialized_cases(args, cases)
    freeze(args.output / f"manifest-D-frozen-realized-{source['revision']}.json",
           dict(source=source["revision"], cases=realized))
    for k, c in realized.items():
        if not (target_root / "fixtures" / k / "fixture.json").is_file():
            raise ValueError(f"Missing frozen fixture {k}")
        if not c.get("e28Failure") and not (target_root / (c["e28Target"] + ".rgb")).is_file():
            raise ValueError(f"Missing native HDR frames for {k}")
    groups = collections.defaultdict(list)
    for k, case in realized.items():
        recipe = plan["cases"][k]
        if recipe["kind"] == "start":
            groups[("direction", recipe["parent"], recipe["seed"])].append(case)
        if recipe["kind"] == "fixture":
            groups[("ground_truth", recipe["scene"], recipe["parent"])].append(case)
    for key, cases_in_group in groups.items():
        valid = [c for c in cases_in_group if not c.get("e28Failure")]
        if len({(c["e28Target"], c["truth_sha256"]) for c in valid}) > 1:
            raise ValueError(f"The fixed ground truth differed across tiers for {key}")
        if key[0] == "direction" and len(valid) > 1:
            def rays(c):
                return [(c["initial"][4 * i + j] - c["truth"][4 * i + j]) / c["e28Distance"]
                        for i in c["active"] for j in range(3)]
            ref = rays(valid[0])
            if any(max(abs(a - b) for a, b in zip(ref, rays(c), strict=True)) > 1e-10 for c in valid[1:]):
                raise ValueError(f"The frozen start direction differed across tiers for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "capture", "pipeline"))
    parser.add_argument("--stage", action="append", default=[])
    parser.add_argument("--project", type=Path, default=ROOT / "results/e31-work/project")
    parser.add_argument("--output", type=Path, default=ROOT / "results/e31")
    parser.add_argument("--assets", type=Path, default=ROOT / "results/e30-work/project")
    parser.add_argument("--requirements", type=Path, default=Path.home() / "Downloads/E31_experiment_requirements_v2.md")
    parser.add_argument("--unity", type=Path, default=ROOT / "results/e17-work/Unity-2022.3.62f3c1/Editor/Unity.exe")
    parser.add_argument("--revision", default="r1")
    parser.add_argument("--features", nargs="*", default=sorted(FEATURES))
    parser.add_argument("--only", help="Run one frozen arm within the requested stage, for native verification.")
    parser.add_argument("--retry-failed", action="store_true", help="Archive explicitly failed native runs before retrying them.")
    parser.add_argument("--sync", action="store_true")
    args = parser.parse_args()
    if not args.revision.isalnum():
        parser.error("revision must be alphanumeric")
    for key in ("project", "output", "assets", "requirements", "unity"):
        setattr(args, key, getattr(args, key).resolve())
    evidence = E30Evidence()
    plan = lock_plan(args, evidence)
    if args.command == "plan":
        print(dict(collections.Counter(a["stage"] for a in plan["arms"])))
        print(f'{len(plan["arms"])} planned new arms; {len({r["receipt"] for r in plan["historical"]})} historical receipts cited')
        return
    source = prepare(args, evidence)
    failures = {}
    if args.command in ("capture", "pipeline"):
        try:
            capture_fixtures(args, evidence, plan, source)
        except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
            if args.command == "capture" or isinstance(error, UnityCompileError):
                raise
            failures["D-freeze"] = str(error)
            print(f"D-freeze unresolved: {error}", flush=True)
        if args.command == "capture":
            return
    for stage in args.stage or (PIPELINE if args.command == "pipeline" else PRIORITY):
        arms = [a for a in plan["arms"] if a["stage"] == stage]
        if args.only:
            arms = [a for a in arms if a["id"] == args.only]
        if not arms:
            parser.error(f"unknown stage {stage}")
        disabled = {a["requires"] for a in arms if a.get("requires") and a["requires"] not in args.features}
        if disabled:
            parser.error(f"{stage} implementation or gate pending: {', '.join(sorted(disabled))}")
        try:
            run_stage(args, plan, source, evidence, stage, arms)
        except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
            if args.command != "pipeline" or isinstance(error, UnityCompileError):
                raise
            failures[stage] = str(error)
            dump(args.output / f"pipeline-issues-{source['revision']}.json", failures)
            print(f"{stage} unresolved: {error}", flush=True)
    if failures:
        parser.exit(1, f"{len(failures)} stages remain unresolved. See the per-revision ledger.\n")


if __name__ == "__main__":
    main()
