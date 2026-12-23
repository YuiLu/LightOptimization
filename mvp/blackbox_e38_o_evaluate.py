"""Seal all returns before rendering held-out/edit images. Neither GT nor edit probes enter LM."""
from collections import defaultdict
import argparse
import io
import json
import zipfile

import numpy as np

from blackbox_e38_o_native import (E,B,P,DOC,ROOT,SID,EXP,load,pre,rows,sources,staged,run,pose_hash,
    write_frozen,sha,git,csv_out,joint_count,rig_f32)
from blackbox_e38_o_probes import grab, read_frame, nrmse
from blackbox_e38_o_inputs import from_scores
from blackbox_e37_o_report import evaluate,truth_catalog

R=pre.WORK/'p0r-aligned-point'
GROUPS={'R-O0':R/'O0','R-repeat':R/'O0-repeat','R-O1':R/'O1',
        **{g:B/g for g in ('R-exact','A-O0','A-O1','A-ladder','B-O0','B-continuation','C-O0','C-repeat')}}


def display(x):
    u=-np.expm1(-np.maximum(0,x))
    return np.where(u<=.0031308,12.92*u,1.055*u**(1/2.4)-.055)


def observations():
    data,_=pre.load_candidate_inputs(pre.WORK)
    ref={v['case']:np.stack(list(map(pre.frames,v['targets']))) for v in data.values()}
    with zipfile.ZipFile(io.BytesIO(git('show',f'{pre.CANDIDATE}:docs/blackbox-e32-c/frozen-inputs.zip'))) as z:
        for case in ('room-near2','complex-free2'):
            held=z.read(f'evaluator/core-held/{case}/pixels.rgb')
            assert sha(held)==json.loads(z.read(f'evaluator/core-held/{case}/render.json'))['target_hash']
            ref[case]=np.frombuffer((R/'targets'/f'{case}.rgb').read_bytes()+held,'<f4').astype(float).reshape(3,-1)
    return ref


def collect():
    results={}
    for group,folder in GROUPS.items():
        if not folder.exists():
            continue
        tasks=load(folder.with_suffix('.json'))['tasks']
        for t in tasks:
            key=t['id']
            p=folder/key
            assert (p/'complete').is_file(),p
            rec=load(p/'result.json')
            assert rec['target_hash']==t['target_hash'] and rec['initial_hash']==pose_hash(t['rig'])
            assert rec['final_hash']==pose_hash(rec['final'])
            assert rec['total_cameras']==rec['hard_cameras']+rec['off_cameras']
            assert rec['lm_time']<=300 and rec['total_time']>0
            results[group,key]=rec
    return results


def score_rig(truth,rig,common,label,physical):
    v=evaluate(truth,rig)
    for j,k in enumerate(v['estimate_slots']):
        physical.append(dict(**common,stage=label,gt_lamp=j+1,estimated_slot=int(k)+1,cm=v['position_cm'][j],
                             relative_I=v['relative_I'][j],pair_pass=int(v['position_cm'][j]<=5 and v['relative_I'][j]<=.05)))
    return {label+'_joint':v['match_count'],label+'_strict':v['strict_match_count'],
            label+'_max_cm':max(v['position_cm']),label+'_max_rel_I':max(v['relative_I'])}


def timeline(rec,p,truth,history,base,checks):
    ledger=rows((p/'scores.csv').read_bytes())
    best=[t for t in ledger if t['new_incumbent']=='1']
    assert best and pose_hash(from_scores(best[-1]))==rec['final_hash']
    assert np.isclose(float(best[-1]['F']),rec['final_F'],atol=1e-14,rtol=1e-10)
    overhead=rec['total_time']-rec['lm_time']
    assert all(float(x['F'])>float(y['F']) for x,y in zip(best,best[1:]))
    first=next((i for i,t in enumerate(best) if joint_count(truth,from_scores(t))==len(truth)),None)
    lost=first is not None and any(joint_count(truth,from_scores(t))<len(truth) for t in best[first+1:])
    for limit in (60,120,300):
        for scope,start in [('refine',overhead)]+([('end_to_end',-history)] if history else []):
            eligible=[t for t in best if float(t['elapsed_s'])-start<=limit]
            keep=eligible[-1] if eligible else None
            checks.append(dict(**base,budget_s=limit,scope=scope,observed=int(rec['total_time']-start>=limit),
                        state='held_after_stop' if rec['total_time']-start<limit else 'at_limit',
                        F=keep['F'] if keep else None,elapsed_s=max(0,float(keep['elapsed_s'])-start) if keep else None,
                        cameras=keep['cameras'] if keep else None,pose_sha256=pose_hash(from_scores(keep)) if keep else None,
                        joint=joint_count(truth,from_scores(keep)) if keep else None))
    mapped=next(t for t in ledger if t['stage']=='lm_initial')
    strict=next((i for i,t in enumerate(best) if joint_count(truth,from_scores(t),.5,.01)==len(truth)),None)
    return dict(first_strict_s=max(0,float(best[strict]['elapsed_s'])-overhead) if strict is not None else None,
                first_strict_cameras=best[strict]['cameras'] if strict is not None else None,
                first_pass_s=max(0,float(best[first]['elapsed_s'])-overhead) if first is not None else None,
                first_pass_cameras=best[first]['cameras'] if first is not None else None,
                lost_after_pass=int(lost),actual_first_sha256=pose_hash(from_scores(mapped)),
                first_frame_sha256=(p/'first-center.csv').read_text().splitlines()[1])


def physics(results,gt):
    trials=[]; physical=[]; timing=[]; checks=[]
    support=load(E/'receipts.json')
    for (group,key),rec in results.items():
        p=GROUPS[group]/key
        scene=rec['scene']
        case=rec['case_id'].removesuffix('-three')
        true=gt[case]
        ref=support.get(key[:-3]) if key.endswith('-N3') else None
        history=ref['pre_spent'] if ref else 0
        common=dict(group=group,id=key,scene=scene,case=case)
        data=timeline(rec,p,true,history,common,checks)
        if ref:
            assert rec['initial_hash']==ref['s0_input'] and data['actual_first_sha256']==ref['s0_mapped']
        for phase in ('initial','final'):
            data.update(score_rig(true,rec[phase],common,phase,physical))
        times=('setup_cameras','candidate_cameras','lm_cameras','total_cameras','hard_cameras','off_cameras',
               'setup_time','candidate_time','lm_time','total_time','cpu_gram_time','gpu_column_time',
               'render_time','readback_time','models','accepted','rejected','blocked_columns')
        timing.append(dict(**common,**{k:rec[k] for k in times},historical_candidate_s=history or None,
                      total_with_prefix_s=rec['total_time']+history,billed_calibration_cameras=len(rec['camera_ids'])))
        trials.append(dict(**common,**data,views=';'.join(map(str,rec['camera_ids'])),
                 initial_F=rec['initial_F'],final_F=rec['final_F'],initial_sqrt_F=np.sqrt(rec['initial_F']),
                 final_sqrt_F=np.sqrt(rec['final_F']),stop=rec['stop'],phase=rec['best_phase'],
                 k=rec['k'],initial_sha256=rec['initial_hash'],final_sha256=rec['final_hash'],target_sha256=rec['target_hash'],
                 gained=int(data['initial_joint']<len(true)==data['final_joint']),retained=int(data['initial_joint']==data['final_joint']==len(true)),
                 status='completed_pass' if data['final_joint']==len(true) else 'completed_fail'))
    return trials,physical,timing,checks


def cost_matches(results,gt):
    costs=[]
    for group,key in results:
        if group=='C-O0':
            members=[('A-O0',key),(group,key)]
            label='views'
        elif group=='A-O0' and key.endswith(('N1','N2','N3')):
            other={'1':'5','2':'4','3':'4'}[key[-1]]
            members=[(group,key),(group,key[:-1]+other)]
            label='N'+key[-1]+'-N'+other
        else:
            continue
        for metric,field in [('cameras','total_cameras'),('elapsed_s','total_time')]:
            cap=min(results[k][field] for k in members)
            for g,ident in members:
                rec=results[g,ident]
                case=rec['case_id'].removesuffix('-three')
                best=[r for r in rows((GROUPS[g]/ident/'scores.csv').read_bytes())
                      if r['new_incumbent']=='1' and float(r[metric])<=cap]
                if not best:
                    raise ValueError('No legal incumbent at common cost')
                r=best[-1]
                v=from_scores(r)
                m=evaluate(gt[case],v)
                costs.append(dict(group=g,id=ident,scene=rec['scene'],case=case,comparison=label,
                   cap=cap,metric=metric,cameras=int(r['cameras']),elapsed_s=float(r['elapsed_s']),
                   joint=m['match_count'],strict=m['strict_match_count'],max_cm=max(m['position_cm']),
                   pose=pose_hash(v),rig=v))
    return costs


def make_plan(results,gt,costs):
    tasks=[]; links=[]
    for scene,count in [(s,n) for s in SID for n in (2,7)]:
        poses={}
        def add(r):
            here=pose_hash(r)
            if here not in poses:
                poses[here]=r
            return here
        for (group,key),r in results.items():
            if scene!=r['scene'] or r['k']!=count:
                continue
            case=r['case_id'].removesuffix('-three')
            truth=gt[case]
            for label in ('initial','final'):
                rig=r[label]
                link=dict(group=group,id=key,stage=label,scene=scene,pose=add(rig),case=case)
                if group in ('A-O0','C-O0','B-continuation') and label=='final':
                    match=evaluate(truth,rig)['estimate_slots']
                    link['edits']=[]
                    for i,slot in enumerate(match):
                        pair=[]
                        for lamps,j in ((truth,i),(rig,slot)):
                            copy=[dict(l) for l in lamps]
                            copy[j]['intensity']/=2
                            pair.append([add(lamps),add(copy)])
                        link['edits'].append(pair)
                links.append(link)
        for item in costs:
            if item['scene']==scene and len(item['rig'])==count:
                assert item['pose']==add(item['rig'])
        rigs=list(poses.values())
        # One calibrated group per scene. Exact duplicates are reused for independent scoring only.
        job=grab(dict(scene=scene,id=scene+'-k'+str(count),rig=rigs[0]),rigs,1,(0,3,4))
        tasks.append(dict(job,k=count))
    return tasks,links


def dim_replays(tasks,links,render):
    # The fitted intensity interval is a solver constraint. A 50% intervention on a light
    # fitted to the lower bound must really halve its intensity, never clamp or retune it.
    permitted={after:before for l in links for p in l.get('edits',[]) for before,after in p}
    extra=[]
    for t in tasks:
        raw=rows((E/'independent'/t['id']/'probes.csv').read_bytes())
        opts={pose_hash(o['lamps']):o['lamps'] for o in t['rig_options']}
        failed=[r['rig_hash'] for r in raw if r['legal']=='0']
        if not failed:
            continue
        rigs=[]
        for h in failed:
            parent=opts[permitted[h]]
            a,b=map(rig_f32,(parent,opts[h]))
            assert np.array_equal(a[:,:3],b[:,:3])
            assert sorted((b[:,3]/a[:,3]).tolist())==[.5]+[1.]*6
            assert min(b[:,3])<np.float32(.055) and min(a[:,3])>=np.float32(.055)
            rigs.extend([parent,opts[h]])
        extra.append(grab(t,rigs,1,(0,3,4)))
    if render and extra:
        injected=sources()
        condition=b'if (!scene.Legal(r)) { log.WriteLine'
        assert injected[EXP].count(condition)==1
        injected[EXP]=injected[EXP].replace(condition,
            b'if (r.Length!=lights.Length || r.Any(l=>!scene.Free(l.p) || !(l.intensity>0 && l.intensity<=PowerMax))) { log.WriteLine')
        with staged(P,injected):
            run(E,'dim-half',extra,'e38-frames')
    return extra


def frames_table(tasks,links,folder,ref,extra):
    by_hash={}
    views=[]; edits=[]
    for t in tasks+extra:
        supplement=t in extra
        p=(E/'dim-half' if supplement else folder)/t['id']
        raw=rows((p/'probes.csv').read_bytes())
        assert len(raw)==len(t['rig_options'])
        for j,(rec,v) in enumerate(zip(raw,t['rig_options'])):
            assert pose_hash(v['lamps'])==rec['rig_hash']
            if rec['legal']!='1' and not supplement:
                continue
            assert rec['legal']=='1'
            if supplement and j%2==0:
                assert sha(by_hash[rec['rig_hash']].read_bytes())==rec['frame_hash']
            file=p/f'{j}-0.rgb'
            assert sha(file.read_bytes())==rec['frame_hash']
            by_hash[rec['rig_hash']]=file
    for link in links:
        base={k:link[k] for k in ('group','id','stage','case')}
        frames=read_frame(by_hash[link['pose']])
        gt=ref[link['case']]
        for view,x,y in zip((0,3,4),frames,gt):
            scale=np.quantile(y[y>0],.9,method='inverted_cdf')
            slog=lambda a: np.sign(a)*np.log1p(abs(a)/scale)
            views.append(dict(**base,view=view,role='held' if view else 'train',raw=nrmse(x,y),
                        log=nrmse(slog(x),slog(y)),display=nrmse(display(x),display(y)),scale=scale,
                        display_mse=np.mean((display(x)-display(y))**2),raw_sse=np.sum((x-y)**2),raw_energy=y@y,
                        frame_sha256=sha(x.astype('<f4').tobytes()),reference_sha256=sha(y.astype('<f4').tobytes())))
        if 'edits' in link:
            for i,pair in enumerate(link['edits']):
                dgt,dest=[read_frame(by_hash[b])[1:]-read_frame(by_hash[a])[1:] for a,b in pair]
                for view,actual,true in zip((3,4),dest,dgt):
                    err=np.sum((actual-true)**2)
                    power=true@true
                    edits.append(dict(**base,gt_lamp=i+1,view=view,error_sq=err,signal_sq=power,
                                 absolute_l2=np.sqrt(err),nrmse=np.sqrt(err/power) if power>1e-20 else None,
                                 low_signal=int(power<=1e-20),hashes=';'.join(q for subset in pair for q in subset)))
    return views,edits,by_hash


def paired(trials,views,edits):
    for t in trials:
        key=t['group'],t['id']
        matched=[r for r in views if (r['group'],r['id'])==key]
        assert len(matched)==6
        for label in ('initial','final'):
            t[label+'_worst_raw']=max(v['raw'] for v in matched if v['stage']==label and v['view']!=0)
        rows0=[r for r in edits if (r['group'],r['id'])==key]
        t['unique_evaluation_views']=3
        t['additional_edited_views_requested']=len(rows0)*2 if rows0 else 0
        if rows0:
            def err(values):
                return np.sqrt(sum(x['error_sq'] for x in values)/sum(x['signal_sq'] for x in values))
            per=[err(rows0[i:i+2]) for i in range(0,14,2)]
            t.update(edit_nrmse=err(rows0),lamp_median=np.median(per),lamp_worst=max(per))
    by={(r['group'],r['id']):r for r in trials}
    pairs=[]
    for group,key in by:
        if group!='C-O0':
            continue
        single,multi=by['A-O0',key],by[group,key]
        a,b=single['final_worst_raw'],multi['final_worst_raw']
        items=('final_joint','final_max_cm','final_worst_raw','edit_nrmse')
        pairs.append(dict(id=key,scene=single['scene'],same_start=single['initial_sha256']==multi['initial_sha256'],
                          **{f'{k}_{suffix}':row[k] for suffix,row in [('one',single),('three',multi)] for k in items},
                          severe=int(b>a*1.25 and b-a>.005),raw_gain=(a-b)/a if a else None))
    return pairs


def main(mode):
    results=collect()
    gt=truth_catalog()
    trials,physical,timing,checks=physics(results,gt)
    if mode=='partial':
        for r in trials:
            if r['group']=='A-O0':
                print(r['id'],r['initial_joint'],r['final_joint'],r['final_max_cm'],r['final_max_rel_I'])
        return
    costs=cost_matches(results,gt)
    tasks,links=make_plan(results,gt,costs)
    write_frozen(E/'independent-index.json',links)
    if mode=='render':
        with staged(P,sources()):
            run(E,'independent',tasks,'e38-frames')
    reference=observations()
    extra=dim_replays(tasks,links,mode=='render')
    views,edits,frames=frames_table(tasks,links,E/'independent',reference,extra)
    for item in costs:
        item.pop('rig')
        a=read_frame(frames[item['pose']])[1:]
        b=reference[item['case']][1:]
        item['worst_raw']=max(nrmse(x,y) for x,y in zip(a,b))
    csv_out('common-budget.csv',costs)
    pairs=paired(trials,views,edits)
    for name,table in [('paired-trials',trials),('physical-errors',physical),('timing',timing),
                       ('budget-checkpoints',checks),('endpoint-images',views),('edit-response',edits),('view-pairs',pairs)]:
        if table:
            csv_out(name+'.csv',table)
    print('scored',len(results),'runs;',len(frames),'unique endpoint rigs and',len(edits),'edit measurements')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['partial','render','score'])
    main(p.parse_args().action)
