"""E38-O fixed-center C3/H1 and independent native endpoint diagnostics."""
import argparse
import itertools
import math

import numpy as np

from blackbox_e38_o_native import (B,E,P,SID,basics,cameras,load,pose,rig_f32,rows,run,sources,
                                   staged,write_frozen,csv_out,pre,sha)
from blackbox_e38_o_archive import blocks,spectrum

PHYSICAL=np.tile([.01,.01,.01,.05],7)
VECTOR_FLOOR=1e-10
SCALAR_FLOOR=1e-15


def fixed(tasks):
    out={k:t for k,t in tasks.items() if k.endswith(('3301-N1','-exact'))}
    for key,item in load(E/'states.json').items():
        out[key]=dict(tasks[item['scene']+'-exact'],id=key,rig=item['rig'])
    assert len(out)==8
    return out


def from_vec(x):
    return np.fromstring(x,sep=';')


def coords(rig):
    a=rig_f32(rig).astype(float)
    a[:,3]=np.log(a[:,3])
    return a.ravel()


def shifted(rig,delta):
    a=(coords(rig)+delta).reshape(7,4)
    a[:,3]=np.exp(a[:,3])
    return pose(a)


def grab(t,rigs,repeats,views=(0,)):
    return dict(basics(t['scene'],t['id'],views),rig=t['rig'],rig_options=[dict(lamps=r) for r in rigs],
                e36_repeats=repeats,**(cameras(t['scene']) if 5 in views else {}))


def read_frame(p):
    return np.fromfile(p,dtype='<f4').reshape(-1,pre.CHANNELS).astype(float)


def residual(rgb,target,scale):
    def log(x):
        return np.sign(x)*np.log1p(np.abs(x)/scale)
    ref=log(target)
    return (log(rgb)-ref)/np.sqrt(ref@ref+1e-12)


def nrmse(x,y):
    return np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-15)


def data_at(job):
    rgb=read_frame(B/'targets'/(job['case_id']+'.rgb'))[0]
    return rgb,job['e36_scales'][0]


def noise_table(states):
    jobs=[grab(t,[t['rig']],3) for t in states.values()]
    p0=run(E,'B-repeat0',jobs,'e38-frames')
    p1,p2=[run(E,f'B-repeat{i}',[dict(t,e36_repeats=1) for t in jobs],'e38-frames') for i in (1,2)]
    out={}
    for name,t in states.items():
        target,scale=data_at(t)
        paths=[p/name/f'0-{j}.rgb' for p,j in ((p0,0),(p0,1),(p0,2),(p1,0),(p2,0))]
        res=[residual(read_frame(f)[0],target,scale) for f in paths]
        values=[float(r@r) for r in res]
        out[name]=dict(case=name,center_F=values[0],same_process=3,cold_extra=2,
             max_raw=max(nrmse(read_frame(a),read_frame(b)) for a,b in itertools.combinations(paths,2)),
             noise_F=max(SCALAR_FLOOR,max(values)-min(values)),
             noise_r=max(VECTOR_FLOOR,max(np.linalg.norm(a-b) for a,b in itertools.combinations(res,2))),
             hashes=';'.join(sha(x.read_bytes()) for x in paths))
    csv_out('center-repeat.csv',list(out.values()))
    return out


def chart(folder):
    scene=load(folder/'scene.json')
    width=[float(np.float32(scene['max'][k])-np.float32(scene['min'][k])) for k in 'xyz']
    return np.tile(width+[math.log(9/.055)],7)


def diagnostic_step(g,b,span,slot=None):
    # Match E31's lamp scaled dense damping before constraining the permitted coordinates.
    diag=np.diag(g).reshape(7,4).max(-1)
    scale=np.maximum(max(1e-10,1e-6*max(diag)),diag).repeat(4)
    domain=np.arange(28) if slot is None else np.arange(slot*4,slot*4+4)
    step=np.zeros(28)
    step[domain]=np.linalg.solve((g+.002*np.diag(scale))[np.ix_(domain,domain)],-b[domain])
    v=(step*span).reshape(7,4)
    v[:,:3]*=np.minimum(1,.24/np.maximum(np.linalg.norm(v[:,:3],axis=1,keepdims=True),1e-30))
    v[:,3]=np.clip(v[:,3],-.28,.28)
    return v.ravel()


def model_outputs(folder,t):
    p=folder/t['id']
    span=chart(p)
    rec=(p/'first-model.csv').read_text().splitlines()
    g=from_vec(rec[0]).reshape(28,28)
    grad=from_vec(rec[1])
    center=pose(from_vec((p/'first-center.csv').read_text().splitlines()[0]).reshape(-1,4))
    j=np.fromfile(p/'J.f32','<f4').reshape(28,-1).astype(float)
    assert np.allclose(j@j.T,g,atol=1e-8,rtol=1e-5)
    target,scale=data_at(t)
    r=residual(read_frame(p/'center.rgb')[0],target,scale)
    first=rows((p/'trust-trials.csv').read_bytes())
    return center,span,j,g,grad,r,first


def plan_probes(models,states,singles,noise):
    spectra=[]; coupling=[]; jobs=[]; ledger={}
    for name,t in {**states,**singles}.items():
        options=[]; index=[]
        for model,folder in models.items():
            if model=='H1' and name in singles:
                continue
            center,span,j,g,b,r,trials=model_outputs(folder,t)
            basis=j*(PHYSICAL/span)[:,None]
            gram=basis@basis.T
            def add(label,step,factor=1):
                options.append(shifted(center,step*factor))
                index.append(dict(case=name,model=model,probe=label,factor=factor))
            add('center',np.zeros(28))
            if name in singles:
                slot=int(name.split('-')[-2])-1
                add('single_fit',diagnostic_step(g,b,span,slot))
                add('full_fit',diagnostic_step(g,b,span))
                v=np.zeros(28);v[4*slot+3]=math.log(.5)
                add('half',v)
                continue
            spectrum_rows=spectrum(gram,name,model)
            for item in spectrum_rows:
                item['valid']=bool(item['sigma']>3*noise[name]['noise_r'])
            spectra.extend(spectrum_rows)
            coupling.extend(dict(model=model,**row) for row in blocks(gram,name))
            weak=[q for q in spectrum_rows if q['valid']][:3]
            steps=[('weak'+str(i+1),from_vec(q['unit_vector'])*PHYSICAL) for i,q in enumerate(weak)]
            if trials:
                steps.append(('actual_LM',from_vec(trials[0]['actual_step'])*span))
            for label,step in steps:
                for factor in (-2,-1,-.5,.5,1,2):
                    add(label,step,factor)
            if model=='C3':
                for j0 in range(28):
                    step=np.zeros(28)
                    step[j0]=math.log(.5) if j0%4==3 else .01
                    add(f'{j0//4+1}-'+('x','y','z','half')[j0%4],step)
        ledger[name]=index
        jobs.append(grab(t,options,3 if name in states else 1, (0,3,4,5,6) if name in states else (0,)))
    csv_out('spectrum.csv',spectra)
    csv_out('coupling.csv',coupling)
    write_frozen(E/'B-index.json',ledger)
    return jobs,ledger


def evaluate(models,states,singles,jobs,index,noise,folder):
    table=[]; extra=[]
    for job in jobs:
        name=job['id']
        t=(states if name in states else singles)[name]
        target,scale=data_at(t)
        center_rgb=None
        p=folder/name
        cache={}
        for i,record in enumerate(index[name]):
            model=record['model']
            if model not in cache:
                cache[model]=model_outputs(models[model],t)
            center,span,J,g,b,r,trials=cache[model]
            proposal=job['rig_options'][i]['lamps']
            delta=(coords(proposal)-coords(center))/span
            predicted=delta@J
            pred_gain=-2*(predicted@r)-predicted@predicted
            row=dict(**record,option=i,legal=(p/f'{i}-0.rgb').exists(),predicted=pred_gain,
                     Jd_norm=np.linalg.norm(predicted),physical_step=';'.join(map(str,delta*span)))
            if not row['legal']:
                table.append(row)
                continue
            if record['probe']=='center':
                center_rgb=read_frame(p/f'{i}-0.rgb')
            observed=[]; extra_noise=[]; cosine=[]; hashes=[]
            for rep in range(job['e36_repeats']):
                file=p/f'{i}-{rep}.rgb'
                hashes.append(sha(file.read_bytes()))
                frame=read_frame(file)
                diff=residual(frame[0],target,scale)-r
                observed.append(-2*(r@diff)-diff@diff)
                extra_noise.append(np.linalg.norm(diff))
                cosine.append(predicted@diff/max(1e-24,np.linalg.norm(predicted)*np.linalg.norm(diff)))
                if name in states:
                    extra.append(dict(**record,option=i,rep=rep,**{f'V{v}_response':nrmse(frame[k],center_rgb[k])
                                     for k,v in enumerate(job['views'])}))
            row.update(actual_min=min(observed),actual_max=max(observed),actual_mean=np.mean(observed),
                       rho=np.mean(observed)/pred_gain if pred_gain>0 else None,alignment=np.mean(cosine),
                       residual_change=np.mean(extra_noise),hashes=';'.join(hashes))
            if name in states:
                row.update(stable_gain=min(observed)>3*noise[name]['noise_F'],
                           above_vector_noise=min(extra_noise)>3*noise[name]['noise_r'])
            table.append(row)
    csv_out('direction-probes.csv',table)
    csv_out('direction-views.csv',extra)


def stall(states):
    history=[t for k,t in states.items() if k.endswith(('A1','A3'))]
    assert len(history)==2
    record=[]
    amplitude=run(B,'B-intensity',history,'e36-amplitude')
    jobs=[]
    for t in history:
        p=load(amplitude/t['id']/'amplitude.json')
        assert p['images']<1000 and p['seconds']<60
        for method,cost,images,rig in [('plain',0.,0,t['rig']),('refit',p['seconds'],p['images'],p['final'])]:
            task=dict(t,id=t['id']+'-'+method,rig=rig,shared_prefix=1000-images,e36_lm_limit=60-cost)
            jobs.append(task)
            record.append(dict(id=task['id'],source=t['id'],method=method,reset=True,refit_time=cost,
                               refit_images=images,initial_F=p['initial_F'],refit_final_F=p['final_F'] if images else None))
    folder=run(B,'B-continuation',jobs)
    for line in record:
        result=load(folder/line['id']/'result.json')
        line.update(total_s=result['total_time']+line['refit_time'],images=result['total_cameras']+line['refit_images'],
                    final_F=result['final_F'],stop=result['stop'],models=result['models'])
        assert line['total_s']<=60 and line['images']<=1000
    csv_out('stall-ledger.csv',record)


def probes():
    tasks=load(E/'selection.json')['tasks']
    states=fixed(tasks)
    singles={k:t for k,t in tasks.items() if '-single-' in k}
    parity=rows((pre.WORK/'p0r-aligned-point/aligned-parity.csv').read_bytes())
    assert len(parity)==8 and all(r['status']=='completed_pass' for r in parity if r['pair']=='O0/O0-repeat')
    with staged(P,sources()):
        noise=noise_table(states)
        models={m:run(B,'B-model-'+m,[dict(t,audit=True,method=m)
                 for t in ({**states,**singles} if m=='C3' else states).values()]) for m in ('C3','H1')}
        jobs,index=plan_probes(models,states,singles,noise)
        folder=run(E,'B-endpoints',jobs,'e38-frames')
        evaluate(models,states,singles,jobs,index,noise,folder)
        run(B,'B-O0',list(singles.values()))
        stall(states)


if __name__=='__main__':
    probes()
