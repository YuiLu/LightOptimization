"""Restore the exact E32-O final host and compare complete recaptures to two GTX 1060 files.

A new capture is an input audit. The historical arm is only eligible on full SHA-256 match.
"""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import time
import zipfile

import numpy as np
from blackbox_e38_o_native import W, ROOT, DOC, UNITY, pre, load, git, write_frozen, sha, csv_out

BASE=ROOT/'docs/blackbox-e32-o'
OUT=W/'spot'
SEED=OUT/'project'
OLD=ROOT/'docs/blackbox-e30'
CASES=('OR-double-spot-color-live','OR-room-color-48D-live')
BYTES=448*256*3*4


def setup():
    m=load(BASE/'manifest.json')
    b=m['batches']['realized-O-R-match']
    source=m['source'][b['code']]
    cases={k:b['cases'][k] for k in CASES}
    assert source['baseline']==pre.L0
    def restore(rel,data):
        path=(SEED/rel).resolve()
        if SEED.resolve() not in path.parents:
            raise ValueError(rel)
        pre.read_bytes(path,data)
    if not (SEED/'.e38-verified').exists():
        for key,meta in load(OLD/'evidence-index.json')['assets'].items():
            data=(OLD/key).read_bytes()
            assert sha(data)==meta['sha256']
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                # E32 setup applies archive members in published order, including older material revisions.
                known={}
                for member in meta['members']:
                    _,expected,rel=member.split('/',2)
                    raw=z.read(member)
                    assert sha(raw)==expected
                    known.setdefault(rel,[]).append(raw)
                for rel,versions in known.items():
                    path=SEED/rel
                    if path.exists() and path.read_bytes() in versions[:-1]:
                        path.write_bytes(versions[-1])
                    restore(rel,versions[-1])
        with zipfile.ZipFile(BASE/'frozen-asset-supplement.zip') as z:
            for rel in source['supplemented_assets']:
                restore(rel,z.read(rel))
        raw=git('archive','--format=zip',pre.L0,'Light/Assets/LightingMvp')
        with zipfile.ZipFile(io.BytesIO(raw)) as z,zipfile.ZipFile(BASE/'source-overlay-final.zip') as overlays:
            for member in z.namelist():
                rel=member.removeprefix('Light/')
                if not member.endswith('/') and rel not in overlays.namelist():
                    restore(rel,z.read(member))
            for member in overlays.namelist():
                restore(member,overlays.read(member))
        if not (SEED/'Library/PackageCache').exists():
            from blackbox_e38_o_workspace import P, MASTER
            cache=next((d/'Library/PackageCache' for d in (P,MASTER) if (d/'Library/PackageCache').is_dir()),None)
            if cache:
                shutil.copytree(cache,SEED/'Library/PackageCache')
    for rel,expected in (source['source']|source['supplemented_assets']).items():
        if sha((SEED/rel).read_bytes())!=expected:
            raise ValueError('E32-O frozen project mismatch: '+rel)
    write_frozen(SEED/'.e38-verified',dict(source=source['code']))
    write_frozen(OUT/'job.json',dict(cases=list(cases.values()),arms=[],source_sha256=source['code'],e30LocalAssets=True))
    print('Verified',len(source['source']),'E32 source records and Classroom supplement')
    return cases


def capture():
    if (SEED/'Temp/UnityLockfile').exists():
        raise ValueError('Seed project busy')
    cmd=[str(UNITY),'-batchmode','-force-d3d11','-job-worker-count','4','-projectPath',str(SEED),
         '-executeMethod','LightingMvp.Editor.NativeRecoveryExperiment.BatchRun','-bbCase','e28-capture',
         '-bbE27Job',str(OUT/'job.json'),'-bbOutput',str(OUT),'-bbE25Inputs',str(OUT/'inputs'),
         '-bbE28Targets',str(OUT/'targets'),'-bbE20Branch','blackbox','-bbE20BaseCommit',pre.L0,
         '-logFile',str(OUT/f'unity-{len(list(OUT.glob("unity-*.log")))}.log')]
    if not (OUT/'launch.json').exists():
        start=time.perf_counter()
        subprocess.run(cmd,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        write_frozen(OUT/'launch.json',dict(wall_s=time.perf_counter()-start,
           assemblies={p.name:sha(p.read_bytes()) for p in (SEED/'Library/ScriptAssemblies').glob('Assembly-CSharp*.dll')}))


def compare(cases,folder):
    from pathlib import Path
    items=[]
    with zipfile.ZipFile(BASE/'training-targets-01.zip') as z:
        for name,v in cases.items():
            key=v['e28Target']
            old=json.loads(z.read('targets/'+key+'.json'))
            # E29 interleaved little-endian uint32 XOR stream, RGB lanes independent.
            raw=z.read('targets/'+key+'.rgb.xor32shuffle')
            delta=np.frombuffer(raw,'u1').reshape(4,-1).T.copy().view('<u4').reshape(-1,3)
            ref=np.bitwise_xor.accumulate(delta,axis=0,dtype=np.uint32).astype('<u4').tobytes()
            assert sha(ref)==old['hash']==v['target_sha256'] and old['framesSha256']==v['frames_sha256']
            item=dict(id=name,filename=key+'.rgb',expected_sha256=old['framesSha256'],historical_gpu=old['gpu'],
                      train_bytes=len(ref),expected_bytes=23*BYTES,available=False,exact=False)
            path=Path(folder)/(key+'.rgb')
            if path.is_file():
                new=path.read_bytes()
                assert len(ref)==3*BYTES and len(new)==23*BYTES
                y=np.frombuffer(ref,'<f4').astype(float)
                x=np.frombuffer(new[:3*BYTES],'<f4').astype(float)
                convert=lambda a:np.sign(a)*np.log1p(abs(a)/old['scale'])
                item.update(available=True,exact=sha(new)==old['framesSha256'],actual_sha256=sha(new),
                       train_equal=ref==new[:len(ref)],train_relative_l2=np.linalg.norm(y-x)/np.linalg.norm(y),
                       log_F=np.linalg.norm(convert(y)-convert(x))**2/np.linalg.norm(convert(y))**2)
                if path.parent==OUT/'targets':
                    meta=load(path.with_suffix('.json'))
                    assert meta['framesSha256']==sha(new) and meta['hash']==sha(new[:len(ref)])
                    item.update(local_gpu=meta['gpu'],repeat=meta['repeat'])
            items.append(item)
            print(item,flush=True)
    csv_out('spot-recapture.csv' if folder==OUT/'targets' else 'spot-transfer.csv',items)
    return all(q['exact'] for q in items)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['stage','capture','verify'])
    p.add_argument('--targets',type=type(ROOT),default=OUT/'targets')
    a=p.parse_args()
    cases=setup()
    if a.action=='capture':
        capture()
    if not compare(cases,a.targets) and a.action!='stage':
        print('Original P1-S requires exact files. Do not substitute a recapture with a different hash.')
