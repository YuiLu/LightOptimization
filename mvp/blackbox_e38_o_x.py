"""Development checks, display-only solver input, and serial E38-X returns."""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from blackbox_e38_o_native import B,E,ROOT,DOC,X,load,pose,write_frozen,sha,staged,P,rows,csv_out
from blackbox_e38_o_capture import WIDTH,HEIGHT,vec,basis,display
from blackbox_e38_o_x_host import BASE,VIEWS,cfg,run_jobs,overlay
from e38_x_search import selector,load_view,fixed_fit,free_fit

N=WIDTH*HEIGHT
SCENES=('room','complex')
CONDITIONS=('AA','BB','CC','BA','CA')
DEV=BASE/'development'
BLIND=BASE/'online'
EVAL=BASE/'evaluator'
OUTPUT=DOC/'autolight'


def geometries(s,vs):
    return [np.load(BASE/'geometry'/f'{s}-{v}'/'surface.npz') for v in vs]


def read_rgb(p):
    return np.fromfile(p,'<f4').reshape(-1,N,3)


def deliver(path,y):
    path.parent.mkdir(exist_ok=True,parents=True)
    data=np.ascontiguousarray(y,dtype='<f4').tobytes()
    if path.exists():
        assert data==path.read_bytes()
    else:
        path.write_bytes(data)
    return sha(data)


def pool(scene):
    size=256 if scene=='room' else 512
    data=rows((E/'pools'/f'{scene}{size}-3301.csv').read_bytes())
    assert len(data)==size and all(int(v['index'])==j for j,v in enumerate(data))
    assert all(v.get('source','uniform')=='uniform' for v in data)
    return np.array([[r[k] for k in 'xyz'] for r in data],'<f4')


def basis_task(s,v,mat):
    g=geometries(s,[v])[0]
    w,p,r,d=basis(g['x'][g['ids']],256)
    task=cfg(s,f'{s}-{v}',mat,[v],x_samples=g['ids'].tolist(),x_dir=list(map(vec,w)),x_pos=list(map(vec,p)),
             x_range=float(r),x_power=float(d*d))
    if v==0:
        task.update(pool_override=list(map(vec,pool(s))))
    return task


def charge(path):
    return {k:float(v) for k,v in rows((path/'charge.csv').read_bytes())[0].items()}


def dev_targets():
    tests=[]
    for scene in SCENES:
        rig=load(B/'B-model-C3'/(scene+'-exact')/'result.json')['initial']
        for mat in 'ABC':
            tests.append(cfg(scene,scene+'-'+mat,mat,VIEWS,rig=rig,x_edits=mat=='A'))
    with staged(P,overlay()):
        a=run_jobs(DEV,'dev-render-1','x-render',tests)
        b=run_jobs(DEV,'dev-render-2','x-render',tests)
        q=run_jobs(DEV,'dev-basis-A','x-basis',[basis_task(s,v,'A') for s in SCENES for v in VIEWS])
        for mat in 'BC':
            run_jobs(DEV,'dev-basis-'+mat,'x-basis',[basis_task(s,0,mat) for s in SCENES])
    audit=[]
    for task in tests:
        s=task['scene']
        mat=task['x_material']
        file=a/task['id']/'full.rgb'
        file2=b/task['id']/'full.rgb'
        sig=(file.parent/'atlas.txt').read_bytes()
        assert sig==(file2.parent/'atlas.txt').read_bytes()
        assert sha(file.read_bytes())==sha(file2.read_bytes())
        y=read_rgb(file)
        v0=read_rgb(a/(s+'-A')/'full.rgb')
        for j,v in enumerate(VIEWS):
            diff=y[j]-v0[j]
            audit.append(dict(scene=s,material=mat,view=v,cold_max_abs=np.max(abs(y[j]-read_rgb(file2)[j])),
                raw_sha256=sha(y[j].tobytes()),atlas_sha256=sha(sig),
                changed_pixels=int((abs(diff).max(-1)>1e-6).sum()),
                delta_rel_l2=np.linalg.norm(diff)/np.linalg.norm(v0[j])))
        if mat=='A':
            disp=display(torch.from_numpy(y)).numpy()
            for m in (1,3):
                deliver(DEV/'targets'/f'{s}-{m}.rgb',disp[:m])
    csv_out('autolight/x-dev-capture.csv',audit)


def start(folder,key,s,material_dir):
    path=folder/'starts'/(key+'.json')
    if path.exists():
        return load(path)
    t=time.perf_counter()
    g=geometries(s,[0])[0]
    train=folder/'targets'/(key+'-1.rgb')
    y=read_rgb(train)[0,g['ids']]
    source=material_dir/(s+'-0')
    samples=np.fromfile(source/'columns.f32','<f4').reshape(-1,10000,3)
    dark=np.fromfile(source/'basis.f32','<f4',count=3*10000).reshape(-1,3)
    xyz=pool(s)
    assert len(samples)==len(xyz)
    r,trace=selector(y,dark,samples,xyz)
    a=dict(key=key,scene=s,rig=pose(r),history=trace,selector_s=time.perf_counter()-t,
           input=sha(train.read_bytes()),pixels=sha(g['ids'].astype('<i4').tobytes()),
           basis=sha((source/'columns.f32').read_bytes()))
    write_frozen(path,a)
    return a


def prefix(s,n,material_dir,selection=None):
    items=[material_dir/(s+'-'+str(v)) for v in VIEWS[:n]]
    q=[charge(p) for p in items]
    # Accounting includes even measured cameras not needed by a specific solver.
    # No sharing discounts across arms. Editor cold startup is separately recorded.
    geo_s=sum(float(g['seconds']) for g in geometries(s,VIEWS[:n]))
    mesh_s=sum(charge(BASE/'geometry'/(s+'-'+str(v)))['total_s'] for v in VIEWS[:n])
    sel=selection['selector_s'] if selection else 0.
    acquisition=sum(a['total_s'] for a in q)
    return dict(seconds=geo_s+mesh_s+sel+acquisition,selection_s=sel,cubemap_s=geo_s,mesh_s=mesh_s,
                acquisition_s=acquisition,train_cameras=int(sum(a['images'] for a in q)),
                faces=n*60000,basis=[sha((p/'basis.f32').read_bytes()) for p in items])


def lm_task(folder,key,n,condition,acquisition,dev=False):
    selection=load(folder/'starts'/(key+'.json'))
    s=selection['scene']
    pre=prefix(s,n,acquisition,selection)
    assert pre['seconds']<298
    case=key+'-'+str(n)
    target=folder/'targets'/(case+'.rgb')
    samples=np.concatenate([g['ids']+i*N for i,g in enumerate(geometries(s,VIEWS[:n]))])
    return cfg(s,key+'-O7-'+str(n),condition[-1],VIEWS[:n],x_samples=samples.tolist(),
               rig=selection['rig'],case_id=case,target_hash=sha(target.read_bytes()),audit=dev,
               method='C3',fixed_scale=1.,e36_lm_limit=299.5-pre['seconds'])


def dev_lm():
    jobs=[]
    q=DEV/'dev-basis-A'
    for s in SCENES:
        start(DEV,s,s,q)
        for n in (1,3):
            jobs.append(lm_task(DEV,s,n,'AA',q,True))
    with staged(P,overlay()):
        one=run_jobs(DEV,'lm-a','x-lm',jobs)
        two=run_jobs(DEV,'lm-b','x-lm',jobs)
    records=[]
    for task in jobs:
        tag=task['id']
        a=one/tag
        b=two/tag
        actual=load(a/'result.json')
        target=read_rgb(DEV/'targets'/(task['case_id']+'.rgb'))
        frame=read_rgb(a/'center.rgb')
        ids=np.array(task['x_samples'])
        im=display(torch.from_numpy(frame)).numpy()
        terms=(im-target).reshape(-1,3)[ids]
        obs=rows((a/'scores.csv').read_bytes())
        measured=float(next(v['F'] for v in obs if v['stage']=='lm_anchor_hard'))
        q=abs(measured-float(np.mean(np.square(terms,dtype=np.float64))))
        channels=(ids[:,None]*3+np.arange(3)).ravel()
        J=np.fromfile(a/'J.f32','<f4').reshape(28,-1)
        masked=np.ones(J.shape[1],bool)
        masked[channels]=False
        assert not J[:,masked].any()
        assert q<1e-6 and np.isfinite(J).all() and np.linalg.norm(J)>0
        for k in ('J.f32','center.rgb','first-center.csv'):
            assert sha((a/k).read_bytes())==sha((b/k).read_bytes()),(tag,k)
        assert [v['rig_xyzI'] for v in obs]==[v['rig_xyzI'] for v in rows((b/'scores.csv').read_bytes())]
        records.append(dict(id=tag,view_count=len(task['views']),sample_count=len(ids),
            display_mse=measured,independent_delta=q,unselected_nonzero=0,
            center_sha256=sha((a/'center.rgb').read_bytes()),j_sha256=sha((a/'J.f32').read_bytes()),
            j_rank=int(np.linalg.matrix_rank(J[:,channels].astype(float))),cold_repeat=True,
            native_s=actual['total_time'],images=actual['total_cameras'],stop=actual['stop']))
    csv_out('autolight/x-dev-o7.csv',records)
    print(records,flush=True)


def proxy_inputs(folder,key,s,n,acquisition,shadows,device):
    views=[]; targets=[]
    y=read_rgb(folder/'targets'/(key+'-'+str(n)+'.rgb'))
    assert len(y)==n
    for j,(v,g) in enumerate(zip(VIEWS[:n],geometries(s,VIEWS[:n]),strict=True)):
        linear=np.fromfile(acquisition/(s+'-'+str(v))/'basis.f32','<f4').reshape(-1,10000,3)
        p=load_view(s,g,linear,shadows,device)
        views.append(p)
        targets.append(p.x.new_tensor(y[j,g['ids']]))
    return views,targets


def trial(folder,key,s,method,acquisition,device='cuda',dev=False):
    n=int(method[-1])
    tag=key+'-'+method
    path=folder/'estimates'/tag
    result=path/'solution.json'
    if result.exists():
        return load(result)
    path.mkdir(exist_ok=True,parents=True)
    gc.collect()
    if device=='cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    fixed=method.startswith('AL7')
    sel=load(folder/'starts'/(key+'.json')) if fixed else None
    pre=prefix(s,n,acquisition,sel)
    begin=time.perf_counter()
    deadline=begin+299-pre['seconds']
    views,y=proxy_inputs(folder,key,s,n,acquisition,method!='AL-U1',device)
    load_s=time.perf_counter()-begin
    points=[]
    def elapsed():
        return time.perf_counter()-begin+pre['seconds']
    stop='converged'
    with (path/'trace.jsonl').open('w',encoding='utf8') as f:
        def record(row):
            now=elapsed()
            item=dict(**row,charged_s=now)
            f.write(json.dumps(item,allow_nan=False)+'\n')
            if row['stage'] in ('initialize','cycle','export','fixed'):
                f.flush()
                if elapsed()<=300:
                    points.append(item)
            if time.perf_counter()>=deadline:
                raise TimeoutError()
        try:
            if fixed:
                xyz=np.array([[*(l['p'][k] for k in 'xyz'),l['intensity']] for l in sel['rig']])
                boxes=np.loadtxt(BASE/'geometry'/(s+'-0')/'bounds.csv',delimiter=',',skiprows=1)
                stop=fixed_fit(views,y,xyz,s,boxes,deadline,record)
            else:
                free_fit(views,y,record)
        except TimeoutError:
            stop='clock'
        except torch.cuda.OutOfMemoryError:
            stop='memory'
    checkpoints={}
    for sec in (60,120,300):
        candidates=[q for q in points if q['charged_s']<=sec]
        checkpoints[sec]=candidates[-1] if candidates else None
    receipt=dict(id=tag,scene=s,method=method,views=VIEWS[:n],pre=pre,stop=stop,load_s=load_s,
                 charged_s=elapsed(),device=device,peak=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                 checkpoints=checkpoints,target_sha=sha((folder/'targets'/(key+'-'+str(n)+'.rgb')).read_bytes()),
                 log_sha=sha((path/'trace.jsonl').read_bytes()))
    write_frozen(result,receipt)
    print(tag,receipt['charged_s'],stop,len(points),flush=True)
    return receipt


def dev_optimizers():
    from e38_x_visibility import test
    test()
    for s in SCENES:
        for method in ('AL7-1','AL7-3','AL-U1','AL-H1','AL-H3'):
            t=trial(DEV,s,s,method,DEV/'dev-basis-A',dev=True)
            assert t['stop']!='memory' and t['checkpoints'].get(300,t['checkpoints'].get('300'))


def developer():
    from blackbox_e38_o_x_host import prepare_geometry
    prepare_geometry()
    from blackbox_e38_o_x_masks import evaluate_masks
    evaluate_masks()
    dev_targets()
    dev_lm()


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['native','optimizers'])
    args=p.parse_args()
    if args.action=='native':
        developer()
    else:
        dev_optimizers()
