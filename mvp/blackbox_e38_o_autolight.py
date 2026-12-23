"""Run the paper algorithm without an online wall cut. Evaluation runs only on sealed returns."""
import argparse
import json
import time
import math
from pathlib import Path
import platform
import numpy as np
import torch

from blackbox_e38_o_capture import (A,OUT,ROOT,AL,K,task,launch,create_proxy,read,lighting,compose,
    sha,write_frozen,acquire,basis,fibonacci,LAYERS,display,Rig)
from e38_autolight_proxy import agreement,unit,attenuation
from e38_autolight_search import Search,Settings


def configurations():
    for name in AL:
        for kind in ('gt','generated'):
            yield name,kind,.03,.04,'primary'
            if kind=='gt':
                for xi in (.01,.02,.04):
                    yield name,kind,xi,.04,'table3'
            for phi in (.02,.08,None):
                yield name,kind,.03,phi,'table4'


def label(name,kind,xi,phi):
    return f"{name}-{kind}-xi{int(xi*100)}-phi{int(phi*100) if phi is not None else 'off'}"


def sources():
    files=['blackbox_e38_o_capture.py','blackbox_e38_o_autolight.py','e38_autolight_proxy.py',
           'e38_autolight_search.py','e38_autolight_cuda.py','E38AutoLight.cs']
    return {p:sha((ROOT/'mvp'/p).read_bytes().replace(b'\r\n',b'\n')) for p in files}


def rig(v,tensor):
    return Rig(tensor.new_tensor(v.get('global_rgb',v.get('global'))),tensor.new_tensor(v['local']).reshape(-1,13),
               torch.as_tensor(v['spot'],device=tensor.device,dtype=torch.bool))


def response_audit(name,p,geo,rgb,n):
    w,loc,r,d=basis(geo['x'][geo['ids']],n)
    dirs=p.x.new_tensor(fibonacci(13))
    k=p.x.new_tensor(w)
    u=unit(p.x.new_tensor(loc)[None]-p.x[:,None])
    delta=p.x.mean(dim=0)[None,None,:]+d*dirs[None,:,:]-p.x[:,None,:]
    radial=attenuation(delta.square().sum(-1),r,1.,True)*d*d
    def compare(prop,omega,observed,divisor):
        actual=(observed.transpose(0,1)-p.emitted[:,None,:])/divisor
        predicted=torch.cat([prop(chunk) for chunk in omega.split(16,dim=1)],1)
        if actual.norm()<=1e-12 or not torch.isfinite(predicted).all():
            raise ValueError('Missing, nonfinite or zero-energy directional response')
        return float((actual-predicted).norm()/actual.norm())
    a=compare(p.main,k[None].expand(len(u),-1,-1),rgb[3:3+n],1.)
    factor=attenuation((p.x.new_tensor(loc)[None]-p.x[:,None]).square().sum(-1),r,1.,True)*d*d
    b=compare(p.local,u,rgb[3+n:3+2*n],factor[...,None])
    c=compare(p.main,dirs[None].expand(len(u),-1,-1),rgb[-26:-13],1.)
    e=compare(p.local,unit(delta),rgb[-13:],radial[...,None])
    white=float((rgb[1]-rgb[0]).norm())
    primary=float((rgb[2]-rgb[0]).norm())
    angular=int(((u*k).sum(-1).amin(-1)>=math.cos(math.radians(5))).sum())/len(u)
    return dict(name=name,basis=n,points=len(u),main_back=a,local_back=b,main_unseen=c,local_unseen=e,
                white=white,primary=primary,angular_coverage=angular,surface_s=float(geo['seconds']),
                area=float(geo['area']),**read(A/f'usage-{n}'/name/'meta.json'))


def init(name,n,device):
    start=time.perf_counter()
    p,geo,rgb=create_proxy(name,device,n)
    fused=device=='cuda' and platform.system()=='Windows'
    if fused:
        p.main.fused=True
        p.local.fused=True
    t=time.perf_counter()
    quality=response_audit(name,p,geo,rgb,n)
    quality.update(load_s=t-start,audit_s=time.perf_counter()-t,fused=fused)
    return p,geo,quality


def optimize(name,kind,xi,phi,device,root,n=256):
    ident=label(name,kind,xi,phi)
    dest=root/ident
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'solution.json').exists():
        print('sealed',ident,flush=True)
        return
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    p,geo,audit=init(name,n,device)
    print('basis audit',name,{k:audit[k] for k in ('main_back','local_back','main_unseen','local_unseen','white','primary')},flush=True)
    (dest/'capture.json').write_text(json.dumps(audit,allow_nan=False,indent=2))
    if max(audit['main_back'],audit['local_back'])>.002 or min(audit['white'],audit['primary'])<=0 or audit['angular_coverage']<.99:
        raise ValueError('Basis/ambient acceptance failed, do not open test inputs')
    target=A/'targets'/name/('display.npy' if kind=='gt' else 'aligned.npy')
    y=p.x.new_tensor(np.load(target)[geo['ids']])
    nu=None if kind=='gt' else p.x.new_tensor(np.load(target.parent/'confidence.npy').reshape(-1)[geo['ids']])
    cfg=Settings(xi=xi,phi=phi)
    write_frozen(dest/'lock.json',dict(name=name,kind=kind,identifier=ident,settings=vars(cfg),source=sources(),
                 target_sha256=sha(target.read_bytes()),basis_sha256=sha((A/f'usage-{n}'/name/'radiance.f32').read_bytes()),
                 device=device,torch=torch.__version__,numpy=np.__version__,count=n,cutoff_s=None))
    path=dest/'cycles.jsonl'
    if path.exists():
        path.rename(dest/f'interrupted-{time.time_ns()}.jsonl')
    with path.open('w',encoding='utf8') as f:
        def record(row):
            if row['stage'] in ('insert','detect','reduce','cycle','stop','rollback','final_refine'):
                print(ident,{k:v for k,v in row.items() if k!='rig'},flush=True)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
        search=Search(p,y,nu,cfg,record)
        out=search.run()
    result=out.export()
    result['global_rgb']=result.pop('global')
    result.update(proxy_loss=float(search.loss(out)),optimizer_s=search.trace[-1]['elapsed'],
                  with_load_audit_s=time.perf_counter()-start,
                  peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                  cycles_sha256=sha(path.read_bytes()))
    write_frozen(dest/'solution.json',result)


def native_score(name,kind,xi,phi,root,held=False):
    ident=label(name,kind,xi,phi)
    dest=root/ident
    pred=read(dest/'solution.json')
    assert sha((dest/'cycles.jsonl').read_bytes())==pred['cycles_sha256']
    scene=name.split('-')[0]
    views=[f'{scene}-3',f'{scene}-4'] if held else [name]
    jobs=[task(v,'deployment',draws=lighting(pred)) for v in views]
    if held:
        assert kind=='gt'
        gt=read(A/'evaluation'/f'{name}.json')
        refs=launch('ref-held-'+name,[task(v,'deployment',draws=lighting(gt)) for v in views])
    else:
        refs=A/('gt-'+name)
    actual=launch('score-'+root.name+'-'+ident+('-held' if held else ''),jobs)
    output=[]
    for v in views:
        geo=np.load(A/'geometry'/v/'surface.npz')
        estimated,c1=compose(actual/v,geo,pred)
        if kind=='gt':
            truth,c0=compose(refs/v,geo,read(A/'evaluation'/f'{name}.json'))
            idx=geo['ids']
            metrics=agreement(c0[idx],c1[idx])
            confidence=np.ones(len(truth))
        else:
            truth=np.load(A/'targets'/name/'aligned.npy')
            confidence=np.load(A/'targets'/name/'confidence.npy').reshape(-1)
            metrics={}
        np.save(dest/f'deployment-{v}.npy',estimated.astype('f4'))
        mse=float(np.average(np.mean((estimated-truth)**2,axis=-1),weights=confidence))
        output.append(dict(ident=ident,view=v,local_count=len(pred['local']),native_display_mse=mse,
                           coverage_fraction=float((confidence>0).mean()),**metrics))
    write_frozen(dest/('held.json' if held else 'score.json'),output)
    print([(r['view'],r['native_display_mse'],r.get('eta')) for r in output],flush=True)


def main(args):
    torch.set_num_threads(4)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested GPU is not available')
    choices=list(configurations())
    assert len(choices)==88 and len({label(*r[:4]) for r in choices})==88
    if args.action=='dev':
        acquire(AL[:1])
        choices=choices[:1]
    elif args.action=='gt':
        acquire(AL)
        choices=[r for r in choices if r[1]=='gt' and r[4]=='primary']
    elif args.action=='tables':
        choices=[r for r in choices if r[1]==args.kind and r[4]!='primary']
    elif args.action=='generated':
        choices=[r for r in choices if r[1]=='generated' and r[4]=='primary']
    elif args.action=='held':
        choices=[r for r in choices if r[1]=='gt' and r[4]=='primary']
        if not all((args.root/label(*r[:4])/'solution.json').exists() for r in choices):
            raise ValueError('Seal all fitting-view solutions before held-out access')
        acquire([s+'-'+str(i) for s in ('complex','room','classroom','cornell') for i in (3,4)])
    for name,kind,xi,phi,_ in choices:
        if args.action!='held':
            optimize(name,kind,xi,phi,args.device,args.root)
        native_score(name,kind,xi,phi,args.root,held=args.action=='held')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['dev','gt','generated','tables','held'])
    parser.add_argument('--kind',choices=['gt','generated'],default='gt')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--root',type=Path,default=A/'paper')
    main(parser.parse_args())
