"""Independent deployment and edits. Run only after all six blind solves are sealed."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter,minimum_filter
from itertools import permutations
from functools import lru_cache

TERMS=[]
ZONE=[]
PERM=[]
COVER=[]

from blackbox_e38_o_x import (BASE,EVAL,DEV,BLIND,OUTPUT,X,P,VIEWS,DOC,CONDITIONS,csv_out,rows,sha,load,
    cfg,staged,overlay,run_jobs,vec,read_rgb,charge,prefix,pose,geometries,write_frozen)
from blackbox_e38_o_x_series import gt,lock
from blackbox_e37_o_report import evaluate,rig_columns
from blackbox_e38_o_evaluate import display
from blackbox_e38_o_probes import nrmse
from e38_autolight_proxy import agreement

OBS=(0,3,4)
BUDGET=(60,120,300)


def ledger():
    result=[]; stages=[]
    for c in CONDITIONS:
        folder=BLIND/c
        for name in X:
            s=name.split('-')[0]
            key=name+'-'+c
            sel=load(folder/'starts'/(key+'.json'))
            for m in (('AL-U1','AL-H1','AL-H3','AL7-1','AL7-3','O7-1','O7-3') if c=='AA' else ('AL7-1','O7-1')):
                ident=name+'-'+m+'-'+c
                n=int(m[-1])
                fixed=m.startswith(('O7','AL7'))
                pre=prefix(s,n,folder/'acquire',sel if fixed else None)
                tag=key+'-'+m
                v=dict(id=ident,blind_id=name,scene=s,method=m,condition='/'.join(c),fit_views=';'.join(map(str,VIEWS[:n])),
                       held_views='3;4',cap_s=300,input='display',opened=True,fixed=fixed,
                       target_sha256=sha((folder/'targets'/(key+'-'+str(n)+'.rgb')).read_bytes()),
                       start_sha256=sha((folder/'starts'/(key+'.json')).read_bytes()) if fixed else None,
                       warm_s=pre['seconds'],selection_s=pre['selection_s'],acquisition_s=pre['acquisition_s'],
                       cube_faces=pre['faces'],prefix_cameras=pre['train_cameras'])
                if m.startswith('O7'):
                    path=folder/'solve'/tag
                    rec=load(path/'result.json')
                    events=rows((path/'scores.csv').read_bytes())
                    assert rec['initial']==sel['rig'] or np.max(abs(arr(rec['initial'])-arr(sel['rig'])))<1e-5
                    v.update(stop=rec['stop'],total_s=charge(path)['total_s']+pre['seconds'],
                             total_cameras=rec['total_cameras']+pre['train_cameras'],
                             solver_native_render_s=rec['render_time'],columns_cpu_s=rec['gpu_column_time'])
                    checkpoint={}
                    for sec in BUDGET:
                        accepted=[r for r in events if float(r['elapsed_s'])+pre['seconds']<=sec and int(r['new_incumbent'])]
                        event=accepted[-1] if accepted else None
                        if event:
                            checkpoint[sec]=dict(rig=rig_columns(event['rig_xyzI']),
                                charged_s=pre['seconds']+float(event['elapsed_s']),stage=event['stage'],
                                mse=float(event['F']),cameras=pre['train_cameras']+int(event['cameras']))
                else:
                    rec=load(folder/'estimates'/tag/'solution.json')
                    assert rec['target_sha']==v['target_sha256']
                    v.update(stop=rec['stop'],total_s=rec['charged_s'],total_cameras=pre['train_cameras'],
                             peak_torch_bytes=rec['peak'],fitting_load_s=rec['load_s'])
                    checkpoint={}
                    for sec in BUDGET:
                        event=rec['checkpoints'][str(sec)]
                        if event:
                            rig=pose(event['xyz_i']) if fixed else event['rig']
                            checkpoint[sec]=dict(rig=rig,charged_s=event['charged_s'],stage=event['stage'],
                                mse=event.get('mse',event.get('loss')),cameras=pre['train_cameras'])
                for sec in BUDGET:
                    stage=checkpoint.get(sec,{})
                    assert stage.get('charged_s',0)<=sec
                    stages.append(dict(id=ident,limit=sec,**stage))
                end=checkpoint.get(300)
                if end:
                    v.update(rig=end['rig'],return_s=end['charged_s'],loss=end['mse'],
                             lamps=len(end['rig']) if fixed else len(end['rig']['local']))
                result.append(v)
    assert len(result)==90 and len(stages)==270
    return result,stages


def arr(r):
    return np.array([[*(v['p'][k] for k in 'xyz'),v['intensity']] for v in r])


def deploy(name,scene,mat,rig,edit,insert=False):
    job=cfg(scene,name,mat,OBS,x_edits=edit)
    if insert:
        job['x_objects']=[vec(t['center']) for t in load(BASE/'objects.json')[scene]]
    if isinstance(rig,list):
        job['rig']=rig
    elif rig['local']:
        job['k']=len(rig['local'])
        job['x_rig']=[dict(position=vec(v[:3]),rgb=vec(v[3:6]),range=v[6],
                 direction=vec(v[8:11]),inner=v[11],outer=v[12],spot=flag)
                 for v,flag in zip(rig['local'],rig['spot'],strict=True)]
    else:
        job['method']='empty'
        job['k']=1
        job['x_edits']=False
    return job


def plan(records):
    jobs={}
    def add(job):
        key=job['id']
        if key in jobs:
            assert jobs[key]==job
        jobs[key]=job
    for name in X:
        s=name.split('-')[0]
        for mat in 'ABCDI':
            add(deploy(name+'-ref-'+mat,s,mat if mat!='I' else 'A',gt(name),mat in 'ABC',mat=='I'))
    for t in records:
        if 'rig' not in t:
            continue
        s=t['scene']
        c=t['condition'].replace('/','')
        if t['fixed']:
            key=t['blind_id']+'-'+c
            sel=load(BLIND/c/'starts'/(key+'.json'))
            add(deploy(key+'-initial',s,c[-1],sel['rig'],True))
        for mat in ('ABCDI' if c=='AA' else c[-1]+'D'):
            add(deploy(t['id']+'-'+mat,s,mat if mat!='I' else 'A',t['rig'],mat in 'ABC',mat=='I'))
    return jobs


def prepare():
    lock()
    records,stages=ledger()
    write_frozen(EVAL/'sealed-90.json',records)
    write_frozen(EVAL/'checkpoints.json',stages)
    jobs=plan(records)
    with staged(P,overlay()):
        run_jobs(EVAL,'deploy','x-render',list(jobs.values()))


@lru_cache(maxsize=6)
def masks(scene,view):
    base=DEV/'masks'/(scene+'-'+str(view))
    normal=np.load(base/'zones.npz')
    zone=normal['material']
    insert=np.load(base.with_name(base.name+'-insert')/'zones.npz')['insert'] if view else None
    return zone,insert


def image(path):
    return read_rgb(path/'full.rgb').astype(float)


def picture(x):
    return np.clip(np.rint(display(x).reshape(256,448,3)[::-1]*255),0,255).astype('u1')


def sig(path,job):
    if (path/'failure.txt').is_file():
        return False,0,'illegal'
    if job.get('method')=='empty':
        return False,0,'empty'
    lines=(path/'atlas.txt').read_text().splitlines()
    signature=lines[0].split(' ',1)[1].split('/')
    assert len(signature)==len(OBS)
    expected=[1 if r['spot'] else 6 for r in job['x_rig']] if job.get('x_rig') else [6]*7
    actual=[]
    for v in signature:
        faces=v.split('|')[-1].split(';')
        counts=[sum(t.startswith(str(i+1)+':') for t in faces) for i in range(len(expected))]
        actual.append(counts)
    return all(s==expected for s in actual),min(map(sum,actual)),json.dumps(actual)


def near_ties(truth,estimated,slots,base):
    d=np.linalg.norm(arr(truth)[:,None,:3]-arr(estimated)[None,:,:3],axis=-1)
    idx=np.arange(7)
    primary=d[idx,slots]
    alternatives=np.array(list(permutations(range(7))))
    dist=d[idx,alternatives]
    maybe=(dist.max(1)<=primary.max()+.001)&(dist.sum(1)<=primary.sum()+.001)
    others=alternatives[maybe]
    rec=dict(**base,near_1mm=len(others),mapping=';'.join(str(i+1) for i in slots))
    PERM.append(rec)
    return others,rec


def measurement(r,ref,job,scene,truth,ledger,lights,edits,base):
    ok,native_faces,counts=sig(r,job)
    reference_ok,_,_=sig(ref,dict(k=7))
    ok=ok and reference_ok
    if not (r/'full.rgb').exists():
        return dict(legal=False,reason=counts)
    a=image(r)
    b=image(ref)
    assert len(a)==len(b)==3 and np.isfinite(a).all() and np.isfinite(b).all()
    fixed='rig' in job
    photo=[]
    out=dict(legal=ok,native_faces=native_faces,shadow_counts=counts,reason='' if ok else ('only empty initialization at timeout' if counts=='empty' else 'incomplete native shadow map'),
             display_mse=float(np.mean((display(a[0])-display(b[0]))**2)),raw_sha256=sha((r/'full.rgb').read_bytes()))
    for i,v in enumerate(OBS):
        x,y=a[i],b[i]
        scale=np.quantile(y[y>0],.9,method='inverted_cdf') if (y>0).any() else 1.
        fn=lambda z:np.sign(z)*np.log1p(abs(z)/scale)
        zone,insert=masks(scene,v)
        mask=insert if job.get('x_objects') else zone
        view=dict(**base,view=v,raw=nrmse(x,y),log=nrmse(fn(x),fn(y)),display=nrmse(display(x),display(y)),
                  display_mse=np.mean((display(x)-display(y))**2),scale=scale,mask_n=int(mask.sum()) if mask is not None else None,
                  masked_raw=nrmse(x[mask],y[mask]) if mask is not None else None,
                  unmasked_raw=nrmse(x[~mask],y[~mask]) if mask is not None else None)
        strength=np.linalg.norm(y,axis=-1)
        positive=strength[strength>1e-8]
        if len(positive)>0:
            low,high=np.quantile(positive,[.1,.9])
            for tag,selected in [('bright_10',strength>=high),('dim_10',strength<=low),
                                 ('region_boundary',maximum_filter(zone.reshape(256,448),3).ravel()^
                                  minimum_filter(zone.reshape(256,448),3).ravel())]:
                if selected.any():
                    ZONE.append(dict(**base,view=v,region=tag,pixels=int(selected.sum()),raw=nrmse(x[selected],y[selected]),
                                     numerator=np.sum((x[selected]-y[selected])**2),denominator=np.sum(y[selected]**2)))
        ledger.append(view)
        photo.append(view)
    out.update(held_raw=max(p['raw'] for p in photo[1:]),v0_raw=photo[0]['raw'])
    if job.get('x_objects'):
        selected=np.stack([masks(scene,v)[1] for v in OBS[1:]])
        out['insert']=nrmse(a[1:][selected],b[1:][selected])
    if fixed:
        match=evaluate(truth,job['rig'])
        options,tie=near_ties(truth,job['rig'],match['estimate_slots'],base)
        out.update(joint=match['match_count'],strict=match['strict_match_count'],
                   max_cm=float(max(match['position_cm'])),max_rel_I=float(max(match['relative_I'])))
        for j,slot in enumerate(match['estimate_slots']):
            lights.append(dict(**base,lamp=j+1,slot=int(slot)+1,cm=match['position_cm'][j],rel_I=match['relative_I'][j]))
    if job['x_edits']:
        u=np.stack([2*(b-read_rgb(ref/f'dim{j+1}.rgb')) for j in range(7)],2)
        p=np.stack([2*(a-read_rgb(r/f'dim{j+1}.rgb')) for j in range(job['k'])],2)
        for i,v in enumerate(OBS):
            metrics=agreement(u[i],p[i])
            photo[i]['eta']=metrics['eta']
            for side in ('coverage','precision'):
                TERMS.extend(dict(**base,view=v,side=side,lamp=j+1,**t) for j,t in enumerate(metrics[side+'_terms']))
            if base['stage']=='final':
                for kind,contrib in (('gt',u),('return',p)):
                    for j in range(contrib.shape[2]):
                        a0=np.linalg.norm(contrib[i,:,j],axis=-1)
                        COVER.append(dict(**base,view=v,side=kind,lamp=j+1,visible=int((a0>1e-6).sum()),
                                          norm=float(np.linalg.norm(a0)),peak=float(a0.max())))
        out['eta']=photo[0]['eta']
        if fixed:
            per=[]; numer=denom=0.
            for j,slot in enumerate(match['estimate_slots']):
                x=p[1:,:,slot]/2
                y=u[1:,:,j]/2
                err=float(np.square(x-y).sum())
                power=float(np.square(y).sum())
                denom+=power
                numer+=err
                value=(err/power)**.5 if power>1e-20 else None
                if value is not None:
                    per.append(value)
                edits.append(dict(**base,lamp=j+1,slot=int(slot)+1,raw_l2=err**.5,
                     numerator=err,denominator=power,nrmse=value,low_signal=value is None))
            if len(options)>1 and denom>1e-20:
                trial=[np.linalg.norm((p[1:,:,option,:]-u[1:])/2)/np.sqrt(denom) for option in options]
                tie.update(edit_min=min(trial),edit_max=max(trial))
            out.update(edit=(numer/denom)**.5 if denom>1e-20 else None,lamp_median=float(np.median(per)) if per else None,
                       lamp_worst=max(per) if per else None)
    return out


def collect():
    records=load(EVAL/'sealed-90.json')
    jobs=plan(records)
    prefix_path=EVAL/'deploy'
    assert all((prefix_path/k/'complete').is_file() for k in jobs)
    lights=[]; views=[]; edits=[]; measured=[]; material=[]; scores=[]; pictures=[]
    for name in X:
        for mat in 'ABCDI':
            ref=prefix_path/(name+'-ref-'+mat)
            assert (ref/'full.rgb').exists(),ref.name
    for t in records:
        ident=t['id']
        name=t['blind_id']
        c=t['condition'].replace('/','')
        s=t['scene']
        ground=gt(name)
        info={k:v for k,v in t.items() if k!='rig'}
        info.update(status='failed',legal=False,held_raw=None,edit=None,insert=None,transfer=None,reason='no legal checkpoint')
        if 'rig' in t:
            def measure(r,m,stage):
                x=measurement(prefix_path/r,prefix_path/(name+'-ref-'+m),jobs[r],s,ground,
                        views,lights,edits,dict(id=ident,material=m,stage=stage))
                scores.append(dict(id=ident,material=m,stage=stage,**x))
                return x
            start={}
            if t['fixed']:
                start=measure(name+'-'+c+'-initial',c[-1],'initial')
                info.update(initial_joint=start.get('joint'),initial_held=start.get('held_raw'),
                            initial_edit=start.get('edit'),initial_display_mse=start.get('display_mse'))
            base=measure(ident+'-'+c[-1],c[-1],'final')
            neutral=measure(ident+'-D','D','neutral')
            info.update(base,neutral_worst=neutral.get('held_raw'))
            def item(variant,mode,values):
                return dict(id=variant,experiment=mode,source=ident,blind_id=name,condition=t['condition'],
                    method=t['method'],fit_views=t['fit_views'],held_views='3;4',
                    status='measured' if values['legal'] else 'failed',legal=values['legal'],
                    held_raw=values.get('held_raw'),edit=values.get('edit'),reason=values.get('reason'))
            if c=='AA':
                transfer=[]
                for m in 'BC':
                    comp=measure(ident+'-'+m,m,'transfer')
                    rec=item(ident+'-'+m,'transfer',comp)
                    rec['material']=m
                    if comp['legal'] and base['legal']:
                        rec['delta_vs_A']=comp['held_raw']-base['held_raw']
                        transfer.append(comp['held_raw'])
                    material.append(rec)
                added=measure(ident+'-I','I','insert')
                info.update(insert=added.get('insert') if added['legal'] else None,
                            transfer=max(transfer) if len(transfer)==2 else None)
            else:
                rec=item(ident,'rebuild' if c[0]==c[-1] else 'mismatch',base)
                rec.update(material=c[-1],initial_held=start.get('held_raw'),initial_edit=start.get('edit'))
                material.append(rec)
            if base['legal']:
                info['status']='measured'
            if name.endswith('x1') and base['legal']:
                mats='ABCI' if c=='AA' else c[-1]
                panels=[]; labels=[]
                for m in mats:
                    ref=prefix_path/(name+'-ref-'+m)
                    ret=prefix_path/(ident+'-'+m)
                    if not (ret/'full.rgb').exists():
                        continue
                    reference=image(ref)
                    pred=image(ret)
                    for i,v in enumerate(OBS):
                        if not i and m=='I':
                            continue
                        x,y=reference[i],pred[i]
                        panels.append(np.concatenate([picture(x),picture(y),picture(abs(x-y))],1))
                        labels.append(m+'-V'+str(v))
                if t['fixed']:
                    match=evaluate(ground,t['rig'])
                    m=c[-1]
                    ref=prefix_path/(name+'-ref-'+m)
                    ret=prefix_path/(ident+'-'+m)
                    x=image(ref)[1]-read_rgb(ref/'dim1.rgb')[1]
                    k=match['estimate_slots'][0]+1
                    y=image(ret)[1]-read_rgb(ret/f'dim{k}.rgb')[1]
                    panels.append(np.concatenate([picture(x),picture(y),picture(abs(x-y))],1))
                    labels.append(m+'-V3-edit-1')
                directory=OUTPUT/'x-frames'
                directory.mkdir(exist_ok=True)
                target=directory/(ident+'.png')
                Image.fromarray(np.concatenate(panels,0)).save(target)
                pictures.append(dict(id=ident,rows=';'.join(labels),columns='reference;return;abs_linear_difference',
                    file=target.name,sha256=sha(target.read_bytes())))
        if 'rig' not in t:
            for m in ('BC' if c=='AA' else c[-1]):
                material.append(dict(id=ident+('-'+m if c=='AA' else ''),source=ident,
                    experiment='transfer' if c=='AA' else 'rebuild' if c[0]==c[-1] else 'mismatch',
                    status='failed',reason=info['reason']))
        measured.append(info)
    assert len(measured)==90 and len(material)==132
    for name,data in [('paired-90',measured),('material-transfer',material),('x-views',views),
        ('x-physical',lights),('x-edits',edits),('x-render',scores),('x-pictures',pictures),('x-terms',TERMS),
        ('x-zones',ZONE),('x-matching',PERM),('x-coverage',COVER)]:
        csv_out('autolight/'+name+'.csv',data)
    print('Measured',sum(r['status']=='measured' for r in measured),'of',len(measured))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','collect','all'])
    action=parser.parse_args().action
    if action!='collect':
        prepare()
    if action!='prepare':
        collect()
