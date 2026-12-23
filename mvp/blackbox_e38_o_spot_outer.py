"""Separate check of the original E36 U0 editor and runtime. No C3-A slot or solver patch."""
import io
import json
from contextlib import contextmanager
import subprocess
import time
import zipfile
import numpy as np
from blackbox_e38_o_spot_run import (HARD,NATIVE,RUNS,e37,include_hard,setup,BASE,SEED,load,
                                     sha,git,ROOT,write_frozen,UNITY)


def archive():
    with zipfile.ZipFile(ROOT/'docs/blackbox-e36-o/native-source.zip') as z:
        spec=json.loads(z.read('source-e36-u1.json'))
        payload=z.read('source-overlay-e36-u1.zip')
    source={}
    def variants(data):
        lf=data.replace(b'\r\n',b'\n')
        return [data,lf,lf.replace(b'\n',b'\r\n'),lf.rstrip(b'\n')+b'\r\n']
    with zipfile.ZipFile(io.BytesIO(payload)) as changes,zipfile.ZipFile(io.BytesIO(
            git('archive','--format=zip',spec['baseline'],'Light/Assets/LightingMvp'))) as base:
        for name,expected in spec['source'].items():
            assert name.startswith('Assets/LightingMvp/') and (SEED/name).resolve().is_relative_to(SEED.resolve())
            pool=[z.read(k) for z,k in [(changes,name),(base,'Light/'+name)] if k in z.namelist()]
            if (SEED/name).exists():
                pool.append((SEED/name).read_bytes())
            source[name]=next(v for blob in pool for v in variants(blob) if sha(v)==expected)
    assert len(source)==130 and not {p for p in (SEED/'Assets/LightingMvp').rglob('*.cs') if p.relative_to(SEED).as_posix() not in source}
    for name,expected in spec['renderer'].items():
        assert sha((SEED/name).read_bytes())==expected
    assert sha((SEED/'Packages/packages-lock.json').read_bytes())==spec['package_lock_sha256']
    for scene,suffix in [('complex','ComplexRoom'),('room','Room')]:
        assert sha((SEED/f'Assets/Scenes/UrpNative{suffix}.unity').read_bytes())==spec['scenes'][scene]
    settings={k:sha((SEED/'ProjectSettings'/k).read_bytes()) for k in spec['settings']}
    delta={k:dict(historical=v,actual=settings[k]) for k,v in spec['settings'].items() if settings[k]!=v}
    assert set(delta)<= {'GraphicsSettings.asset'}
    # This host uses its own URP global settings asset. Record drift, never rewrite a historical hash.
    key=(SEED/'Assets/UniversalRenderPipelineGlobalSettings.asset.meta').read_text().split('guid: ')[1].splitlines()[0]
    assert key in (SEED/'ProjectSettings/GraphicsSettings.asset').read_text()
    return spec,source,dict(code=spec['code'],source=spec['source'],settings_delta=delta,
           settings_count=len(settings),renderer=spec['renderer'],scenes={k:spec['scenes'][k] for k in ('complex','room')},
           package_lock=spec['package_lock_sha256'],global_settings=sha((SEED/'Assets/UniversalRenderPipelineGlobalSettings.asset').read_bytes()))


@contextmanager
def restore(source):
    if (SEED/'Temp/UnityLockfile').exists() or not (SEED/'.e38-verified').is_file():
        raise ValueError('Requires the same unlocked Spot editor')
    edits={SEED/k:v for k,v in source.items() if not (SEED/k).is_file() or (SEED/k).read_bytes()!=v}
    old={p:p.read_bytes() if p.exists() else None for p in edits}
    meta=[p.with_name(p.name+'.meta') for p,b in old.items() if b is None and not p.name.endswith('.meta')]
    assert not any(p.exists() for p in meta)
    try:
        for p,v in edits.items():
            p.write_bytes(v)
        for k,v in source.items():
            assert (SEED/k).read_bytes()==v
        yield
    finally:
        for p,v in old.items():
            if v is None:
                if p.exists() and p.read_bytes()==edits[p]:
                    p.unlink()
            else:
                p.write_bytes(v)
        for p in meta:
            if p.is_file() and p.resolve().is_relative_to(SEED.resolve()):
                p.unlink()


def run():
    setup()
    cases,arms,_=e37.install_inputs(NATIVE,load(BASE/'manifest.json'),NATIVE/'targets')
    include_hard(cases,arms)
    spec,source,lock=archive()
    orig=load(ROOT/'docs/blackbox-e36-o/manifest.json')
    u0=next(r for r in orig['arms'] if r['id']==HARD[1])
    assert u0['code']==spec['code'] and u0['policy']=='e33-unlock' and u0['e33Unlock']==0
    out=RUNS/'outer'
    job=out/'job.json'
    write_frozen(out/'sources.json',lock)
    write_frozen(job,dict(cases=list(cases.values()),arms=[dict(u0,id=k,case=k) for k in cases],
                          source_sha256=spec['code'],e30LocalAssets=True))
    if not (out/'process.json').exists():
        if (out/'arms').exists():
            raise ValueError('Incomplete E36 attempt. Inspect before replay.')
        with restore(source):
            cmd=[str(UNITY),'-batchmode','-force-d3d11','-job-worker-count','4','-projectPath',str(SEED),
                 '-executeMethod','LightingMvp.Editor.NativeRecoveryExperiment.BatchRun','-bbCase','e27-run',
                 '-bbE27Job',str(job),'-bbOutput',str(out),'-bbE25Inputs',str(out/'inputs'),
                 '-bbE28Targets',str(NATIVE/'targets'),'-bbE20Branch','blackbox','-bbE20BaseCommit',spec['baseline'],
                 '-logFile',str(out/'unity.log')]
            print('E36 original U0 adapter, 4 starts, unmodified scripts',flush=True)
            start=time.perf_counter()
            proc=subprocess.run(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            write_frozen(out/'process.json',dict(return_code=proc.returncode,wall_seconds=time.perf_counter()-start,
               assemblies={p.name:sha(p.read_bytes()) for p in sorted((SEED/'Library/ScriptAssemblies').glob('Assembly-CSharp*.dll'))}))
            proc.check_returncode()
    for name,case in cases.items():
        r=load(out/'arms'/name/'result.json')
        assert r['status']=='completed' and r['targetSha256']==case['target_sha256'] and r['sourceSha256']==spec['code']
        assert r['policy']=='e33-unlock' and 0<r['optimizationSeconds']<=300
        for key in ('initial','truth'):
            assert np.allclose(r[key],case[key],atol=4e-16,rtol=0)
        print(name,r['stop'],r['loss'],r['heldRaw'],flush=True)
    setup()


if __name__=='__main__':
    run()
