"""Lock project methods on development fixtures before generating a single blind target."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from blackbox_e38_o_x import (BASE,DEV,BLIND,EVAL,SCENES,CONDITIONS,ROOT,DOC,OUTPUT,E,X,VIEWS,P,
    load,sha,rows,write_frozen,staged,overlay,cfg,run_jobs,read_rgb,display,deliver,charge,
    basis_task,start,lm_task,trial,csv_out,pool)
from blackbox_e38_o_x_host import VIEWS


def lock():
    checks=rows((OUTPUT/'x-dev-o7.csv').read_bytes())
    assert len(checks)==4 and all(q['cold_repeat']=='True' for q in checks)
    assert len(rows((OUTPUT/'x-dev-capture.csv').read_bytes()))==18
    assert (OUTPUT/'x-masks.csv').exists()
    assert all(int(t['j_rank'])==28 and float(t['independent_delta'])<1e-6 for t in checks)
    tests={}
    for s in SCENES:
        for m in ('AL-U1','AL-H1','AL-H3','AL7-1','AL7-3'):
            file=DEV/'estimates'/(s+'-'+m)/'solution.json'
            ret=load(file)
            assert ret['checkpoints']['300'] and ret['stop']!='memory'
            tests[s+'-'+m]=sha(file.read_bytes())
    modules=['blackbox_e38_o_x.py','blackbox_e38_o_x_host.py','blackbox_e38_o_x_masks.py',
             'blackbox_e38_o_x_series.py','e38_x_search.py','e38_x_visibility.py','E38X.cs',
             'e38_autolight_search.py','e38_autolight_proxy.py','e38_autolight_cuda.py']
    cfg0=load(DOC/'protocol.json')
    write_frozen(OUTPUT/'x-lock.json',dict(development=tests,
        protocol=sha((DOC/'protocol.json').read_bytes()),sealed_input_draws=cfg0['blind_draws'],
        order=X,conditions=CONDITIONS,views=VIEWS,held=[3,4],shared_start='display correlation and bounded refit at V0',
        returned='last completed cycle or export for free, epoch for AL7, recorded legal incumbent for O7',
        mapping='native fixed global, native URP range falloff, analytical display, local-only free K',
        inserted=load(BASE/'objects.json'),materials={k:cfg0['AL'][k] for k in ('regions','B','C')},
        acquisition='one measured acquisition per scene/condition charged in full per arm incl uniform dictionary',
        prefix='No reuse discount. Unity process boot separate. 300 s including assembly of S0 and native slot binding.',
        limits=[60,120,300],basis=256,samples_per_view=10000,mu=.05,xi=.03,phi=.04,
        sources={m:sha((ROOT/'mvp'/m).read_bytes().replace(b'\r\n',b'\n')) for m in modules},
        overlays={k:sha(v) for k,v in overlay().items()},
        pools={s:sha(pool(s).tobytes()) for s in SCENES}))


def gt(id0):
    assert (OUTPUT/'x-lock.json').is_file()
    path=E/'preregister-v2'/id0/'rig.json'
    expected=next(v['target'] for v in rows((DOC/'manifest-status.csv').read_bytes())
                  if v['group']=='X/M' and v['id']==id0)
    assert sha(path.read_bytes())==expected
    return load(path)['lamps']


def training():
    lock()
    tasks=[]
    for name in X:
        scene=name.split('-')[0]
        for mat in 'ABC':
            tasks.append(cfg(scene,name+'-'+mat,mat,VIEWS if mat=='A' else [0],rig=gt(name)))
    with staged(P,overlay()):
        folder=run_jobs(EVAL,'train','x-render',tasks)
    records=[]
    for t in tasks:
        p=folder/t['id']
        target=read_rgb(p/'full.rgb')
        assert len(target)==len(t['views']) and np.isfinite(target).all()
        rendered=display(torch.from_numpy(target)).numpy()
        mat=t['x_material']
        for c in CONDITIONS:
            if c[0]!=mat:
                continue
            key=t['id'][:-1]+c
            for n in ((1,3) if c=='AA' else (1,)):
                path=BLIND/c/'targets'/(key+'-'+str(n)+'.rgb')
                records.append(dict(id=key,cameras=n,format='RGB32 display',pixels=448*256*n,
                    sha256=deliver(path,rendered[:n]),native_job=t['id'],**charge(p)))
    assert len(records)==36
    csv_out('autolight/x-display-targets.csv',records)


def run_native(c):
    lock()
    folder=BLIND/c
    views=VIEWS if c=='AA' else (0,)
    assert c in CONDITIONS
    with staged(P,overlay()):
        acq=run_jobs(folder,'acquire','x-basis',[basis_task(s,v,c[-1]) for s in SCENES for v in views])
        jobs=[]
        for name in X:
            key=name+'-'+c
            s=name.split('-')[0]
            start(folder,key,s,acq)
            for n in ((1,3) if c=='AA' else (1,)):
                jobs.append(lm_task(folder,key,n,c,acq))
        run_jobs(folder,'solve','x-lm',jobs)


def run_al(c):
    lock()
    folder=BLIND/c
    assert c in CONDITIONS
    for name in X:
        key=name+'-'+c
        for m in (('AL7-1','AL7-3','AL-U1','AL-H1','AL-H3') if c=='AA' else ('AL7-1',)):
            trial(folder,key,name.split('-')[0],m,folder/'acquire')


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['lock','targets','native','al'])
    p.add_argument('--condition',choices=CONDITIONS,default='AA')
    a=p.parse_args()
    if a.step=='lock':
        lock()
    elif a.step=='targets':
        training()
    elif a.step=='native':
        run_native(a.condition)
    elif a.step=='al':
        run_al(a.condition)
