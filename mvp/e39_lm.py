"""Conditional fixed-centre test. Only after the blind gates and repeated forward diagnostic."""
import time,sys,json,zipfile
import torch
import numpy as np
from e39_replay import A,W,D,out,rows,read,sha
from e39_forward import F,local_model,load_geo,image,tag
from blackbox_e38_o_probes import chart,diagnostic_step,coords,shifted,PHYSICAL,from_vec
from blackbox_e38_o_x import cfg,run_jobs,P,staged,overlay,charge,deliver,pose
from blackbox_e38_o_evaluate import display
from blackbox_e38_o_x_diagnostics import display_jac,state

BASE=W/'P1'
METHODS=['C3','H1','proxy']


def eligible():
    gates=read(D/'gates.json')
    if gates['mapping_main'] or gates['warning_pass']: return False
    history=rows(A/'x-reacquire.csv')
    current=rows(D/'material-forward.csv')
    effects=[]
    for s in ('room','complex'):
        old=next(r for r in history if r['scene']==s and r['material']=='C')
        v=next(r for r in current if r['scene']==s and r['material']=='C' and r['cache']=='fresh' and
               r['directions']=='256' and r['component']=='all' and r['probe']=='rig' and r['region']=='all')
        effects.append(float(old['fresh_rel'])>1 and float(v['linear_rel'])>1)
    return all(effects)


def frozen():
    with zipfile.ZipFile(A.parent/'solver-receipts.zip') as z:
        for name in ('room256-3319-A0','room256-3319-A1','complex512-3337-A0','complex512-3337-A3'):
            t=json.loads(z.read('blind/B-model-C3/'+name+'/result.json'))
            for m in ('A','C'):
                yield name+'-'+m,t['scene'],m,t['initial']


def observations(s,m):
    raw=image(F/'native'/tag(s,m,True)/'full.rgb')
    return display(raw).astype('<f4')


def acquire():
    tasks=[]
    for key,s,m,initial in frozen():
        ids=load_geo(s)['ids']
        digest=deliver(BASE/'targets'/(key+'.rgb'),observations(s,m))
        for method in METHODS[:2]:
            tasks.append(cfg(s,key+'-'+method,m,views=[0],method=method,x_samples=ids.tolist(),rig=initial,
                       case_id=key,target_hash=digest,audit=True,fixed_scale=1.,e36_lm_limit=299.5))
    with staged(P,overlay()):
        run_jobs(BASE,'native','x-lm',tasks)


def center(path):
    v=from_vec((path/'first-center.csv').read_text().splitlines()[0]).reshape(7,4)
    return pose(v)


def native_loss(array,y,ids):
    return ((display(array[ids].astype(float))-y[ids])/np.sqrt(3*len(ids))).reshape(-1)


@torch.no_grad()
def directions():
    torch.set_num_threads(2)
    plans=[]; matrices={}
    for key,s,m,initial in frozen():
        models={}
        ref=BASE/'native'/(key+'-C3')
        rig=center(ref)
        ids=load_geo(s)['ids']
        y=observations(s,m)
        rgb=image(ref/'center.rgb')
        residual=native_loss(rgb,y,ids)
        span=chart(ref)
        for method in METHODS:
            start=time.perf_counter()
            if method=='proxy':
                p=local_model(s,m,256,True,'cuda',model_only=True)
                u=state(rig,p)
                torch.cuda.synchronize()
                load=time.perf_counter()-start
                begin=time.perf_counter()
                j=display_jac(p,u)*span[None,:]/np.sqrt(len(ids)*3)
                cost=time.perf_counter()-begin
                acq=charge(F/'basis'/(tag(s,m,True)+'-256'))
                seconds=acq['total_s']+load+cost
                cameras=int(acq['images'])
                del p,u
            else:
                folder=BASE/'native'/(key+'-'+method)
                assert np.array_equal(coords(center(folder)),coords(rig))
                assert np.array_equal(image(folder/'center.rgb'),rgb)
                j=np.fromfile(folder/'J.f32','<f4').reshape(28,-1,3)[:,ids].reshape(28,-1).T.astype(float)
                info=charge(folder)
                seconds=info['total_s']
                cameras=int(info['images'])
                load=0.
                cost=0.
            assert j.shape==(30000,28) and np.isfinite(j).all()
            start=time.perf_counter()
            g=j.T@j
            b=j.T@residual
            v=diagnostic_step(g,b,span)
            solve_s=time.perf_counter()-start
            size=np.linalg.norm(v/PHYSICAL)
            models[method]=(size,v,seconds,solve_s,load,cost,cameras)
            matrices[key+'-'+method]=dict(gram=g.tolist(),gradient=b.tolist(),span=span.tolist(),
                center=rig,residual_ss=residual@residual,step=v.tolist(),J_sha=sha(j.astype('<f8').tobytes()))
        minimum=min(v[0] for v in models.values())
        assert minimum>0
        for method,(norm,step,total,calc,load,fd,cams) in models.items():
            for mul in [.5,1.,2.]:
                name=key+'-'+method+'-'+str(int(2*mul))
                proposal=shifted(rig,step*minimum*mul/norm)
                plans.append(dict(id=name,case=key,scene=s,material=m,method=method,
                  initial_norm=norm,length=minimum*mul,scale=mul,actual_length=np.linalg.norm((coords(proposal)-coords(rig))/PHYSICAL),
                  rig=proposal,setup_s=total,lm_s=calc,fit_proxy_s=load,proxy_jac_s=fd,setup_cameras=cams,
                  faces=60000 if method=='proxy' else 0))
        print('steps',key,minimum,flush=True)
    from blackbox_e37_o_preflight import write_frozen
    write_frozen(BASE/'plans.json',plans)
    write_frozen(D/'lm-models.json',matrices)


def test():
    plans=read(BASE/'plans.json')
    jobs=[]
    for key,s,m,_ in frozen():
        rig=center(BASE/'native'/(key+'-C3'))
        jobs.append(cfg(s,key+'-ref',m,rig=rig))
    for p in plans:
        jobs.append(cfg(p['scene'],p['id'],p['material'],rig=p['rig']))
    with staged(P,overlay()):
        folder=run_jobs(BASE,'returns','x-render',jobs)
    table=[]
    for p in plans:
        name,s,m,key=p['id'],p['scene'],p['material'],p['case']
        ids=load_geo(s)['ids']
        target=observations(s,m)
        d=folder/name
        accepted=False
        def cost(path):
            r=native_loss(image(path/'full.rgb'),target,ids)
            return r@r
        a=cost(folder/(key+'-ref'))
        legal=not (d/'failure.txt').exists()
        b=cost(d) if legal else None
        gain=a-b if legal else None
        row=dict(p)
        row['rig']=json.dumps(p['rig'],separators=(',',':'))
        control=charge(folder/(key+'-ref'))
        geo=float(load_geo(s)['seconds'])+charge(F/'geometry'/(s+'-0'))['total_s'] if p['method']=='proxy' else 0.
        row.update(geometry_s=geo,control_s=control['total_s'],control_cameras=control['images'],
                   legal=legal,F_before=a,F_after=b,gain=gain,accepted=legal and gain>3e-12,
                   test_cameras=charge(d)['images'],test_s=charge(d)['total_s'])
        table.append(row)
    out('lm-step.csv',table)
    for method in METHODS:
        subset=[r for r in table if r['method']==method]
        print(method,'legal',sum(r['legal'] for r in subset),'accepted',sum(r['accepted'] for r in subset))


if __name__=='__main__':
    if not eligible():
        print('No proxy Jacobian test triggered')
    elif sys.argv[1]=='native': acquire()
    elif sys.argv[1]=='directions': directions()
    elif sys.argv[1]=='test': test()
