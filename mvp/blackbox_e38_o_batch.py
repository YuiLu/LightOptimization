"""Serial AL-Full acquisition and deployments with grouped Editor cold starts."""
from pathlib import Path
import shutil
import gc
import argparse
import time
import json
import torch
import numpy as np
from blackbox_e38_o_autolight import (A,AL,launch,lighting,read,label,optimize,native_score,
    configurations,task,write_frozen,compose,sources,init)
from blackbox_e38_o_capture import stage,geometry,bases,POSES,design,sha

PAPER=A/'paper'


def surfaces(names):
    for name in names:
        path=A/'geometry'/name/'surface.npz'
        if not path.exists():
            t=time.perf_counter()
            data=geometry(name)
            np.savez(path,**data,seconds=time.perf_counter()-t)
        with np.load(path) as scene:
            assert len(np.unique(scene['ids']))==10000
            print(name,scene['area'],scene['seconds'],flush=True)


def mirror(path,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for f in ('meta.json','radiance.f32','complete'):
        if not (dest/f).exists():
            shutil.copyfile(path/f,dest/f)
        assert sha((dest/f).read_bytes())==sha((path/f).read_bytes())


def checked_launch(tag,tasks):
    # Warm up Classroom's material import and check the black frame twice before use.
    # Keep the rejected raw acquisition and the unmodified warmup traces on disk.
    if not any(t['scene']=='classroom' for t in tasks):
        return launch(tag,tasks)
    warm=[]
    for t in tasks:
        draws=t['draws']
        if t['scene']=='classroom':
            assert not draws[0]['lights']
            warm.append(dict(t,draws=[draws[0]]*3+draws))
        else:
            warm.append(t)
    folder=launch(tag+'-warm',warm)
    dest=A/(tag+'-validated')
    for t in tasks:
        name=t['id']
        if t['scene']!='classroom':
            mirror(folder/name,dest/name)
            continue
        out=dest/name
        out.mkdir(parents=True,exist_ok=True)
        data=np.fromfile(folder/name/'radiance.f32','<f4').reshape(len(t['draws'])+3,-1,3)
        check=dict(id=name,first_peak=float(np.nanmax(data[0])),retained_peak=float(data[3].max()),
                   repeat_max=float(abs(data[2]-data[3]).max()),discarded=3)
        print('Classroom',check,flush=True)
        if not np.isfinite(data[2:]).all() or check['repeat_max']>1e-6 or check['retained_peak']>.061:
            raise ValueError('Unstable Classroom emission after warm-up')
        data[3:].tofile(out/'radiance.f32')
        for f in ('meta.json','complete'):
            shutil.copyfile(folder/name/f,out/f)
        write_frozen(out/'dark-check.json',check)
    return dest


def acquire():
    stage()
    surfaces(AL)
    tasks=[]
    for name in AL[1:]:
        with np.load(A/'geometry'/name/'surface.npz') as geo:
            tasks.append(bases(name,geo,256))
    path=launch('batch-basis-256',tasks)
    for t in tasks:
        if t['scene']!='classroom':
            mirror(path/t['id'],A/'usage-256'/t['id'])
    gt={k:read(A/'evaluation'/f'{k}.json') for k in AL}
    assert all(gt[k]==design(k) for k in AL)
    folder=launch('batch-reference',[task(k,'deployment',draws=lighting(gt[k])) for k in AL[1:]])
    c='classroom-0'
    fix=checked_launch('classroom-basis',[t for t in tasks if t['scene']=='classroom'])
    recapture=checked_launch('classroom-gt',[task(c,'deployment',draws=lighting(gt[c]))])
    for src,dst in [(fix/c,A/'usage-256'/c),(recapture/c,A/('gt-'+c)/c)]:
        dst.mkdir(parents=True,exist_ok=True)
        for f in ('radiance.f32','meta.json','complete'):
            shutil.copyfile(src/f,dst/f)
    for k in AL[1:]:
        dest=A/('gt-'+k)/k
        if k!=c:
            mirror(folder/k,dest)
        with np.load(A/'geometry'/k/'surface.npz') as geo:
            img,_=compose(dest,geo,gt[k])
        y=A/'targets'/k/'display.npy'
        y.parent.mkdir(exist_ok=True,parents=True)
        if not y.exists() or (k==c and (A/'invalid-dark.npy').exists() and
                              sha(y.read_bytes())==sha((A/'invalid-dark.npy').read_bytes())):
            np.save(y,img.astype('f4'))
        assert np.array_equal(np.load(y),img.astype('f4'))


def batch_score(choices,tag,held=False):
    tasks=[]; links=[]
    for name,kind,xi,phi,_ in choices:
        ident=label(name,kind,xi,phi)
        dest=PAPER/ident
        r=read(dest/'solution.json')
        if (dest/('held.json' if held else 'score.json')).exists():
            continue
        scenes=[name.split('-')[0]+'-'+str(k) for k in (3,4)] if held else [name]
        cases=[('score-paper-'+ident+('-held' if held else ''),r)]
        if held:
            cases.append(('ref-held-'+name,read(A/'evaluation'/(name+'.json'))))
        for prefix,rig in cases:
            for v in scenes:
                t=task(v,'deployment',draws=lighting(rig))
                t['id']=prefix+'-'+v
                tasks.append(t)
                links.append((t['id'],A/prefix/v))
    if tasks:
        root=checked_launch(tag,tasks)
        for i,dest in links:
            mirror(root/i,dest)
        for name,kind,xi,phi,_ in choices:
            path=PAPER/label(name,kind,xi,phi)/('held.json' if held else 'score.json')
            if not path.is_file():
                native_score(name,kind,xi,phi,PAPER,held)


def one_trial(v):
    if not (PAPER/label(*v[:4])/'solution.json').exists():
        start=time.perf_counter()
        before=torch.cuda.memory_reserved()
        gc.collect()
        torch.cuda.empty_cache()
        print('Allocator reset',label(*v[:4]),before,torch.cuda.memory_reserved(),
              time.perf_counter()-start,flush=True)
    optimize(*v[:4],'cuda',PAPER)


def run(action):
    torch.set_num_threads(4)
    primary=[v for v in configurations() if v[1]=='gt' and v[-1]=='primary']
    frozen=read(PAPER/label(*primary[0][:4])/'lock.json')['source']
    for file,digest in frozen.items():
        if file=='blackbox_e38_o_autolight.py':
            from blackbox_e38_o_lock import ROOT
            initial=(ROOT/'mvp'/file).read_text().replace(
                'angular=int(((u*k).sum(-1).amin(-1)>=math.cos(math.radians(5))).sum())/len(u)',
                'angular=float(((u*k).sum(-1).amin(-1)>=math.cos(math.radians(5))).float().mean())')
            assert digest in (sha(initial.encode()),sources()[file])
        else:
            assert digest==sources()[file]
    if action in ('gt','all'):
        acquire()
        for v in primary:
            one_trial(v)
        batch_score(primary,'batch-gt-fit')
    if action in ('tables','all'):
        for k in AL:
            arms=[v for v in configurations() if v[1]=='gt' and v[0]==k and v[-1]!='primary']
            for v in arms:
                one_trial(v)
            batch_score(arms,'batch-gt-tables-'+k)
    if action in ('held','all'):
        assert all((PAPER/label(*v[:4])/'solution.json').exists() for v in primary)
        surfaces([s+'-'+str(i) for s in POSES for i in (3,4)])
        batch_score(primary,'batch-gt-held',True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['gt','tables','held','all'])
    run(p.parse_args().action)
