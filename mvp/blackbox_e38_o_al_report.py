"""Build separate AL replication, ablation and adaptation ledgers from sealed files.

Run with the experiment interpreter. Independent verification does not import torch.
"""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import numpy as np
from blackbox_e38_o_native import X, DOC, W, ROOT, sha, csv_out
from blackbox_e38_o_autolight import A, AL, K, OUT, label, read, configurations, sources
from blackbox_e38_o_package import save
from blackbox_e38_o_batch import PAPER


def phase_cost(trace):
    sums=defaultdict(float)
    prev=0.
    inside=False
    for row in trace:
        stage=row['stage']
        if stage=='detect':
            inside=True
        action='insert' if inside else ('refine' if stage in ('lower_envelope','refine','final_refine')
                        else 'reduction' if stage in ('merge_fit','candidate','single','joint','zero_drop','reduce')
                        else 'control')
        assert row['elapsed']>=prev
        sums[action]+=row['elapsed']-prev
        prev=row['elapsed']
        if stage=='insert':
            inside=False
    return {k+'_s':sums[k] for k in ('insert','refine','reduction','control')}


def metadata(name):
    d=read(A/'usage-256'/name/'meta.json')
    g=read(A/'geometry'/name/'meta.json')
    with np.load(A/'geometry'/name/'surface.npz') as t:
        depth,ids=t['depth'],t['ids']
        return dict(name=name,triangles=g['triangles'],surface_points=len(ids),visible_fraction=(depth>0).mean(),
             depth_min=float(np.min(depth[ids])),depth_max=float(np.max(depth[ids])),
             basis_views=d['images'],render_s=d['render_s'],readback_s=d['readback_s'],
             sample_sha=sha(ids.astype('<i8').tobytes()),geometry_sha=sha((A/'geometry'/name/'triangles.f32').read_bytes()),
             camera_sha=sha(json.dumps([g['world'],g['projection']],sort_keys=True).encode()),
             gt_sha=sha((A/'evaluation'/(name+'.json')).read_bytes()),
             basis_sha=sha((A/'usage-256'/name/'radiance.f32').read_bytes()),
             gt_display_sha=sha((A/'targets'/name/'display.npy').read_bytes()))


def quality_terms(row,key):
    terms=row[key+'_terms']
    ok=[q['agreement'] for q in terms if q['denominator']>0]
    return len(terms)-len(ok),np.mean(ok) if ok else None


def scores(trial,entries,all_terms,deployments,root):
    ident=trial['id']
    fits=read(root/'score.json')
    assert len(fits)==1
    held=read(root/'held.json') if (root/'held.json').is_file() else []
    for r in fits+held:
        role='fit' if r in fits else 'held'
        nc,c=quality_terms(r,'coverage')
        npred,p=quality_terms(r,'precision')
        support=None if c is None or p is None or c+p<=0 else 2*c*p/(c+p)
        obs=r['view']
        for kind in ('coverage','precision'):
            for j,term in enumerate(r[kind+'_terms']):
                all_terms.append(dict(id=ident,view=obs,role=role,kind=kind,lamp=j+1,**term))
        output=root/('deployment-'+obs+'.npy')
        mse=r['native_display_mse']
        sample_base=dict(id=ident,view=obs,role=role,gt_zero=nc,return_zero=npred,
                         coverage=r['coverage'],precision=r['precision'],eta=r['eta'],
                         eta_supported_only=support,display_mse=mse,coverage_fraction=r['coverage_fraction'],
                         deployment_sha256=sha(output.read_bytes()))
        if role=='fit':
            trial.update({k:v for k,v in sample_base.items() if k not in ('view','id','role')})
            trial['status']='measured' if r['eta'] is not None else 'measured_eta_undefined'
            path=A/('score-paper-'+ident)/obs
            y=A/'targets'/obs/'display.npy'
            sample_base['display_npy_mse']=float(np.mean((np.load(y).astype(float)-np.load(output))**2))
        else:
            path=A/('score-paper-'+ident+'-held')/obs
        meta=read(path/'meta.json')
        sample_base.update(images=meta['images'],render_s=meta['render_s'],readback_s=meta['readback_s'],
                        linear_basis_sha256=sha((path/'radiance.f32').read_bytes()))
        entries['native/'+ident+'/'+obs+'.json']=path/'meta.json'
        deployments.append(sample_base)
    trial['held_views']=len(held)
    trial['held_eta_mean']=np.mean([r['eta'] for r in held]) if len(held)==2 and all(r['eta'] is not None for r in held) else None
    if held:
        trial['held_display_mse_mean']=np.mean([r['native_display_mse'] for r in held])


def project():
    if (OUT/'x-lock.json').exists() and (OUT/'x-render.csv').exists():
        return  # Sealed project deployments are published by blackbox_e38_o_x_eval.
    cfg=read(DOC/'protocol.json')['AL']
    arms=[]; materials=[]
    for name in X:
        for method,variants in [(m,['A/A']) for m in cfg['models']]+[(m,cfg['materials']) for m in ('AL7-1','O7-1')]:
            for condition in variants:
                item=dict(id=name+'-'+method+'-'+condition.replace('/',''),blind_id=name,method=method,
                    condition=condition,fit_views='0;5;6' if method.endswith('3') else '0',held_views='3;4',
                    cap_s=300,input='display',status='blocked',opened=False,
                    reason='pending independent AL interface validation and frozen display/Hard methods',
                    warm_s=None,total_s=None,legal=None,edit=None,insert=None,held_raw=None)
                arms.append(item)
                if condition!='A/A':
                    materials.append(dict(**item,experiment='rebuild' if condition[0]==condition[-1] else 'mismatch'))
                else:
                    for material in ('B','C'):
                        materials.append(dict(**{**item,'id':item['id']+'-'+material,'condition':'A/A to '+material},
                                            experiment='transfer'))
    assert len(arms)==len(set(t['id'] for t in arms))==90
    assert len(materials)==6*(14+8)
    csv_out('autolight/paired-90.csv',arms)
    csv_out('autolight/material-transfer.csv',materials)


def summary():
    main=[]; ablations=[]; audit=[]; deployed=[]; terms=[]; cost=[]
    entries={}; log=[]
    for file in sorted(A.glob('*-time.json')):
        row=read(file)
        cost.append(dict(process=file.name.removesuffix('-time.json'),wall_s=row['wall_s'],
                      source=row['source'],**row['binary']))
        entries['process/'+file.name]=file
    for p in (A/'views.json',A/'assets.json',A/'initial-coverage.json',A/'first-audit.py',
              A/'development-log.jsonl',A/'development-dense.jsonl',A/'search-linear.py'):
        if p.is_file():
            entries['audit/'+p.name]=p
    for path in A.glob('*-validated/*/dark-check.json'):
        entries['audit/'+path.relative_to(A).as_posix()]=path
    for folder in ('sensitivity','audit'):
        for path in (A/folder).glob('*.json*'):
            entries['supplement/'+folder+'/'+path.name]=path
    for name in AL:
        data=metadata(name)
        loc=PAPER/label(name,'gt',.03,.04)
        q=read(loc/'capture.json')
        data.update({k:q[k] for k in ('area','surface_s','points','main_back','local_back','main_unseen','local_unseen',
                      'white','primary','angular_coverage','load_s','audit_s','fused','gpu','unity')})
        data.update(cube_faces=q['points']*6,side=32,retained_frames=541)
        audit.append(data)
        for path in [A/'evaluation'/f'{name}.json',A/'usage-256'/name/'meta.json',A/'geometry'/name/'meta.json']:
            entries['source/'+path.relative_to(A).as_posix()]=path
    for n,k,x,f,group in configurations():
        ident=label(n,k,x,f)
        trial=dict(id=ident,view=n,target=k,group=group,xi=x,phi='off' if f is None else f,
               gt_lights=K[AL.index(n)] if k=='gt' else None,nominal_views=1,wall_cap_s=None,
               status='blocked' if k=='generated' else 'pending',
               reason='missing original targets and authorized multi-input generation model' if k=='generated' else '')
        (main if group=='primary' else ablations).append(trial)
        dest=PAPER/ident
        if not (dest/'solution.json').is_file():
            continue
        sol=read(dest/'solution.json')
        lock=read(dest/'lock.json')
        assert lock['cutoff_s'] is None and lock['count']==256 and lock['identifier']==ident
        assert lock['target_sha256']==next(d['gt_display_sha'] for d in audit if d['name']==n)
        assert lock['basis_sha256']==next(d['basis_sha'] for d in audit if d['name']==n)
        trace=[json.loads(v) for v in (dest/'cycles.jsonl').read_bytes().splitlines()]
        assert sha((dest/'cycles.jsonl').read_bytes())==sol['cycles_sha256']
        assert trace[-1]['stage']=='export' and not trace[1]['rig']['local']
        for path in dest.iterdir():
            if path.suffix in ('.json','.jsonl') and not path.name.startswith('interrupted-'):
                entries['returns/'+ident+'/'+path.name]=path
        for row in trace:
            log.append(dict(id=ident,**row))
        trial.update(status='sealed_awaiting_score',return_lights=len(sol['local']),spots=sum(sol['spot']),
               cycles=sum(r['stage']=='cycle' for r in trace),inserted=sum(r['added'] for r in trace if r['stage']=='insert'),
               rollback=sum(r['stage']=='rollback' for r in trace),proxy_loss=sol['proxy_loss'],
               optimizer_s=sol['optimizer_s'],with_load_audit_s=sol['with_load_audit_s'],
               peak_torch_bytes=sol['peak_bytes'],cycle_sha256=sol['cycles_sha256'],**phase_cost(trace))
        if (dest/'score.json').exists():
            scores(trial,entries,terms,deployed,dest)
    assert len(main)==16 and len(ablations)==72
    for name,rows in (('replication',main),('ablations',ablations),('capture-audit',audit),('agreement-terms',terms),
                      ('native-deployments',deployed),('process-times',cost)):
        csv_out('autolight/'+name+'.csv',rows)
    (OUT/'cycle-trace.jsonl').write_bytes(b''.join((json.dumps(v,allow_nan=False,separators=(',',':'))+'\n').encode() for v in log))
    save('autolight/receipts.zip',entries)
    print('AL-Full',len(main),len(ablations),len(deployed),'deployments',len(log),'events')


if __name__=='__main__':
    summary()
    project()
