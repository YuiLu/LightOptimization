"""Run E37's blind mixed control and independently execute the unmodified O source."""

import argparse
from contextlib import contextmanager
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

import blackbox_e32c as native
from blackbox_e34c import put,unpack_csv
import blackbox_e37_inputs as plan

MIXED = "U-35023-A-U0"
CHANNELS = 448*256*3
GTB = "aedd109a7d7f2a49ae11ce19692bde16714fa59b80538527e53225a58a26fa1f"


def source_file(path):
    return plan.git("show",f"{plan.SOURCE}:{path}")


def decoded(data):
    columns=np.frombuffer(data,dtype=np.uint8).reshape(4,-1).T.copy()
    delta=columns.view("<u4").reshape(-1,3)
    return np.bitwise_xor.accumulate(delta,axis=0,dtype=np.uint32).astype("<u4",copy=False).tobytes()


def prepare(args):
    root=args.work/"typed"
    frozen=json.loads(source_file("docs/blackbox-e35-o/frozen-protocol.json"))
    sample=dict(frozen["preregistration"]["gt"]["B"],id=MIXED)
    with zipfile.ZipFile(io.BytesIO(source_file("docs/blackbox-e36-o/native-online.zip"))) as z:
        folder=f"arms/{MIXED}"
        s=json.loads(z.read(f"{folder}/frozen-render-inputs.json"))
        prior=json.loads(z.read(f"{folder}/result.json"))
        cameras=unpack_csv(z.read(f"{folder}/observation-cameras.csv"))
        put(root/"history/result.json",z.read(f"{folder}/result.json"))
        put(root/"history/observation-cameras.csv",z.read(f"{folder}/observation-cameras.csv"))
        put(root/"history/e33-unfreeze.csv",z.read(f"{folder}/e33-unfreeze.csv"))
        put(root/"history/branch-trace.csv",z.read(f"{folder}/branch-trace.csv"))
    sample["initial"]=s["initial"]
    if np.max(np.abs(np.asarray(sample["truth"])-s["truth"]))>2e-15 or \
       any(native.sha(np.asarray(s[k],dtype="<f8").tobytes())!=s[k+"Float64Sha256"] for k in ("initial","truth")):
        raise ValueError("Historical mixed chart or pose hash changed.")
    sample["truth"]=s["truth"]
    with zipfile.ZipFile(io.BytesIO(source_file("docs/blackbox-e35-o/frozen-native-GT-B.zip"))) as z:
        target=decoded(z.read(f"targets/{GTB}.rgb.xor32shuffle"))
        meta=json.loads(z.read(f"targets/{GTB}.json"))
        obs=decoded(z.read(f"observations/{GTB}.rgb.xor32shuffle"))
        obs_hash=z.read(f"observations/{GTB}.sha256").decode().strip()
        if native.sha(obs)!=obs_hash or native.sha(target)!=meta["framesSha256"]:
            raise ValueError("Historical mixed RGB archive changed.")
    train=target[:3*CHANNELS*4]
    if native.sha(train)!=s["targetSha256"] or prior["targetSha256"]!=s["targetSha256"]:
        raise ValueError("Mixed training target differs from O U0 receipt")
    for camera in cameras[:3]:
        v=int(camera["view"])
        if native.sha(train[v*CHANNELS*4:(v+1)*CHANNELS*4])!=camera["target_sha256"]:
            raise ValueError("Mixed train camera hash changed.")
    put(root/"blind/training.rgb",train)
    put(root/"reference/targets"/f"{GTB}.rgb",target)
    put(root/"reference/targets"/f"{GTB}.json",native.payload(meta))
    put(root/"reference/observations"/f"{GTB}.rgb",obs)
    put(root/"reference/observations"/f"{GTB}.sha256",obs_hash.encode())
    independent=obs[2*CHANNELS*4:]
    frame_bytes=896*512*3*4
    if len(independent)!=2*frame_bytes or any(native.sha(independent[i*frame_bytes:(i+1)*frame_bytes])!=cameras[5+i]["target_sha256"] for i in range(2)):
        raise ValueError("Mixed held-out observations differ.")
    put(root/"evaluator/held.rgb",independent)
    native.dump(root/"evaluator/spec.json",dict(case=sample,held_sha256=native.sha(independent),
                    held_cameras=cameras[5:7],scale=meta["scale"],historical_success=prior["pass"]))
    blind=dict(sample)
    del blind["truth"]
    fields=dict(input=blind,training_sha256=native.sha(train),scale=meta["scale"],diagnostics=True,preset="U0")
    for suffix,backend in (("experimental",plan.MODES[1]),("frozen",plan.MODES[0])):
        native.dump(root/"blind"/f"{suffix}.json",dict(fields,backend=backend))
    arm_config=dict(id=MIXED,case=MIXED,stage="U",method="C3",policy="e33-unlock",e28=True,e31Ledger=True,
        e31Seconds=300,cap=1_000_000,e30WorldTrust=True,e28AnchorDirection=True,e30StableNumeric=True,gpu=True,
        e30FitViews=3,e32InputAudit=True,e32SingleView=False,e28Save=False,e33Unlock=0)
    native.dump(root/"reference/job.json",dict(cases=[sample],arms=[arm_config],source_sha256=plan.SOURCE,e30LocalAssets=True))
    return root


def unity(args,log,entry,fields):
    if log.exists():
        i=2
        while log.with_stem(log.stem+f"-{i}").exists():
            i+=1
        log=log.with_stem(log.stem+f"-{i}")
    cmd=[str(args.unity),"-batchmode","-force-d3d11","-job-worker-count","4",
         "-projectPath",str(args.project),"-executeMethod",f"LightingMvp.Editor.NativeRecoveryExperiment.{entry}"]
    cmd.extend(x for name,value in fields.items() for x in (f"-{name}",str(value)))
    cmd.extend(("-logFile",str(log)))
    print(f"{entry}: {log}",flush=True)
    subprocess.run(cmd,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


@contextmanager
def original_optimizer_sources(args):
    """Install the actual O sources only for reference runs. Restore every path on exit."""
    repo="Light/Assets/LightingMvp/"
    files=plan.git("diff","--name-only",plan.L0,plan.SOURCE,"--",repo).decode().splitlines()
    files=[r for r in files if Path(r).suffix in (".cs",".meta")]
    originals={}
    receipt={}
    for name in files:
        path=args.project/"Assets/LightingMvp"/name.removeprefix(repo)
        if (args.project/"Assets/LightingMvp").resolve() not in path.resolve().parents:
            raise ValueError(f"Unsafe source overlay {path}")
        originals[path]=(path.read_bytes() if path.is_file() else None,path.with_name(path.name+".meta").is_file())
    try:
        for name,path in zip(files,originals):
            payload=source_file(name)
            path.write_bytes(payload)
            receipt[name]=native.sha(payload.replace(b"\r\n",b"\n"))
        native.dump(args.work/"O-source-overlay.json",dict(commit=plan.SOURCE,files=receipt))
        yield
    finally:
        for path,(data,had_meta) in originals.items():
            if data is not None:
                path.write_bytes(data)
            else:
                path.unlink(missing_ok=True)
                if not had_meta:
                    path.with_name(path.name+".meta").unlink(missing_ok=True)


def run_original(args,root,ref):
    with original_optimizer_sources(args):
        out=root/"reference"
        if not (out/"arms"/MIXED/"result.json").exists():
            unity(args,out/"unity-source-mixed.log","BatchRun",dict(bbCase="e27-run",bbE27Job=out/"job.json",
                bbOutput=out,bbE25Inputs=out/"inputs",bbE28Targets=out/"targets",bbE20Branch="blackbox",
                bbE20BaseCommit=plan.SOURCE))
        source_result=native.load(out/"arms"/MIXED/"result.json")
        if source_result["status"]!="completed":
            raise ValueError(f"Original mixed O runner did not finish: {source_result['stop']}")
        for role,items in plan.cases_by_role(ref):
            tasks=[dict(x,id=x["id"]+"-source",e37_backend=plan.MODES[0],e37_diagnostics=True) for x in items]
            native.call(args,args.work/"blind",f"source-{role}",role,tasks)


def run_typed(args,root):
    for role in ("experimental","frozen"):
        out=root/"integrated"/role
        if (out/"result.json").is_file():
            continue
        out.mkdir(parents=True,exist_ok=True)
        unity(args,out/"unity-mixed.log","BatchE37Typed",dict(e37TypedJob=root/"blind"/f"{role}.json",e37Output=out))


def evaluate(args,root):
    evaluator=root/'evaluator'
    source=native.load(root/'reference/arms'/MIXED/'result.json')
    fixtures=dict(source=source,**{mode:native.load(root/'integrated'/mode/'result.json') for mode in ('experimental','frozen')})
    rigs=[dict(id=f'{mode}-{phase}',pose=result[phase]) for mode,result in fixtures.items() for phase in ('initial','final')]
    job=evaluator/'job.json'
    native.dump(job,dict(native.load(evaluator/'spec.json'),rigs=rigs))
    out=evaluator/'native'
    if not (out/'mixed-held.csv').is_file():
        out.mkdir(parents=True,exist_ok=True)
        unity(args,out/'unity-held.log','BatchE37TypedEvaluate',dict(e37EvaluationJob=job,e37Output=out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","source","integrated"))
    p.add_argument("--work",type=Path,default=plan.WORK)
    p.add_argument("--project",type=Path,default=native.PROJECT)
    p.add_argument("--unity",type=Path,default=native.LOCAL_UNITY)
    args=p.parse_args()
    root=prepare(args)
    if args.action=="source":
        run_original(args,root,native.load(args.work/"frozen-inputs.json"))
    if args.action=="integrated":
        run_typed(args,root)


if __name__=="__main__":
    main()
