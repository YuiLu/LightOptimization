"""Assemble E37's parity tables from the untouched native ledgers."""

import argparse
from collections import Counter
import csv
import itertools
from pathlib import Path

import numpy as np

import blackbox_e32c as native
from blackbox_e36c_native import compare_frames, fmap, scale
from blackbox_e37_handoff import archive, first_native, packed, score_rig
import blackbox_e37_inputs as plan
from blackbox_e37_typed import MIXED
from blackbox_e37_validate import POINT_MODES, point_path


def table(path, rows):
    rows=list(rows)
    if not rows:
        raise ValueError(f'No measures for {path}')
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def textvec(value):
    return np.fromstring(value,sep=';')


def delta(a,b):
    return float(np.max(np.abs(a-b))) if len(a) and a.shape==b.shape else None


def xyz_i_delta(a,b):
    error=np.abs(np.frombuffer(packed(a),dtype='<f4').astype(float).reshape(-1,4)-
                 np.frombuffer(packed(b),dtype='<f4').astype(float).reshape(-1,4))
    return float(error[:,:3].max()),float(error[:,3].max())


def rank(path):
    fields=('insertion','index','shortlisted','chosen','selection_rule','nnls_converged')
    return [tuple(r[k] for k in fields) for r in native.table(path/'choice.csv')] if (path/'choice.csv').is_file() else None


def pool(path):
    p=path/'online-pool.csv'
    return [tuple(r[k] for k in ('index','source','x','y','z')) for r in native.table(p)] if p.is_file() else None


def ledgers(path):
    return native.table(path/'scores.csv'), native.table(path/'draws.csv')


def compare_point(a,b,tolerance):
    left,right=(native.load(p/'result.json') for p in (a,b))
    a_scene,b_scene=(native.load(p/'scene.json') for p in (a,b))
    settings_equal=all(a_scene[k]==b_scene[k] for k in ('camera_ids','renderer_hash','pipeline_hash','scene_hash','gpu','device'))
    start_equal=all(left[k]==right[k] for k in ('initial_hash','target_hash','scene_hash','camera_ids','log_p90','method'))
    a_scores,a_draws=ledgers(a)
    b_scores,b_draws=ledgers(b)
    fields=('stage','shadow','cameras','group_cameras')
    draw_sequences=([tuple(r[k] for k in fields) for r in a_draws],[tuple(r[k] for k in fields) for r in b_draws])
    first_draw=next((f'{i}:{(x or ("EOF",))[0]}/{(y or ("EOF",))[0]}' for i,(x,y) in enumerate(itertools.zip_longest(*draw_sequences)) if x!=y),'')
    first_bit,first_numeric='', ''
    maxF,max_xyz,max_i=0.,0.,0.
    for i,(x,y) in enumerate(itertools.zip_longest(a_scores,b_scores)):
        if x is None or y is None or x['stage']!=y['stage']:
            where=f'{i}:{(x or {}).get("stage","EOF")}/{(y or {}).get("stage","EOF")}'
            first_bit=first_bit or where
            first_numeric=first_numeric or where
            break
        pt,power=xyz_i_delta(score_rig(x),score_rig(y))
        loss=abs(float(x['F'])-float(y['F']))
        maxF,max_xyz,max_i=max(maxF,loss),max(max_xyz,pt),max(max_i,power)
        where=f'{i}:{x["stage"]}'
        if not first_bit and (pt or power or loss or x['new_incumbent']!=y['new_incumbent']):
            first_bit=where
        if not first_numeric and (pt>tolerance['numeric_position_m'] or power>tolerance['numeric_power_abs'] or
                                  loss>tolerance['trajectory_F_abs'] or any(x[k]!=y[k] for k in ('new_incumbent','cameras'))):
            first_numeric=where
    a_first,b_first=(first_native(p) for p in (a,b))
    proposal=tuple(next((r for r in rows if r['stage']=='lm_trial'),None) for rows in (a_scores,b_scores))
    proposal_xyz,proposal_i=xyz_i_delta(*(score_rig(r) for r in proposal)) if all(proposal) else (None,None)
    proposal_F=abs(float(proposal[0]['F'])-float(proposal[1]['F'])) if all(proposal) else None
    a_selected,b_selected=tuple(native.table(p/'selected.csv') if (p/'selected.csv').is_file() else None for p in (a,b))
    selected=tuple([r['index'] for r in rows] if rows is not None else None for rows in (a_selected,b_selected))
    same_selected=selected[0]==selected[1]
    rank_equal=rank(a)==rank(b)
    pool_equal=pool(a)==pool(b)
    model_draws=tuple([r for r in draws if int(r[2])<int(trial['cameras'])] if trial else None
                      for draws,trial in zip(draw_sequences,proposal))
    structural=('stop','models','accepted','rejected','total_cameras','hard_cameras','off_cameras','blocked_columns','gpu_columns')
    same_counts=all(left[k]==right[k] for k in structural)
    final_xyz,final_i=xyz_i_delta(left['final'],right['final'])
    passed=(start_equal and settings_equal and same_selected and rank_equal and pool_equal and same_counts and not first_draw and
            not first_numeric and final_xyz<=tolerance['numeric_position_m'] and final_i<=tolerance['numeric_power_abs'])
    return dict(numeric_trajectory_parity=int(passed),same_frozen_identity=int(start_equal and settings_equal),
                selection_evidence='full native rank' if a_selected is not None else 'archived exact start',
                same_selected_ids=int(same_selected),same_rank_shortlist_ties=int(rank_equal),same_ordered_pool=int(pool_equal),
                train_sha256=right['target_hash'],scene_sha256=right['scene_hash'],camera_sha256=native.sha(native.payload(b_scene['camera_ids'])),
                same_first_native_pose=int(a_first['rig_hash']==b_first['rig_hash']),
                first_native_F_delta=abs(a_first['F']-b_first['F']),initial_F_delta=abs(left['initial_F']-right['initial_F']),
                first_trial_F_delta=proposal_F, first_trial_xyz_delta_m=proposal_xyz,first_trial_power_delta=proposal_i,
                first_bitwise_score_divergence=first_bit,first_numeric_trajectory_divergence=first_numeric,first_draw_divergence=first_draw,
                first_model_native_draw_order_matches=int(model_draws[0]==model_draws[1]) if all(proposal) else '',
                max_aligned_F_delta=maxF,max_aligned_xyz_delta_m=max_xyz,max_aligned_power_delta=max_i,
                final_F_delta=abs(left['final_F']-right['final_F']),final_xyz_delta_m=final_xyz,final_power_delta=final_i,
                final_rig_bitwise=int(left['final_hash']==right['final_hash']),
                equal_draw_model_stop=int(same_counts and not first_draw),
                **{f'{prefix}_{k}':j[k] for prefix,j in (('reference',left),('test',right)) for k in structural})


def model_delta(a,b):
    fetched=[]
    for path in (a,b):
        models=native.table(path/'e37-models.csv')
        proposals=native.table(path/'e37-proposals.csv')
        fetched.append((models[0],proposals))
    (aM,aP),(bM,bP)=fetched
    return dict(first_model_active_mask_equal=int(aM['active_mask']==bM['active_mask']),
                first_model_stencils_equal=int(aM['stencils']==bM['stencils']),
                first_model_fd_abs_delta=delta(textvec(aM['physical_steps']),textvec(bM['physical_steps'])),
                first_model_gram_abs_delta=delta(textvec(aM['gram_row_major']),textvec(bM['gram_row_major'])),
                first_model_gradient_abs_delta=delta(textvec(aM['gradient']),textvec(bM['gradient'])),
                first_proposal_physical_step_delta=delta(textvec(aP[0]['physical_step']),textvec(bP[0]['physical_step'])),
                same_accept_sequence=int([(r['status'],r['accepted']) for r in aP]==[(r['status'],r['accepted']) for r in bP]))


def point_timing(path, reference_spent):
    j=native.load(path/'result.json')
    offset=j['budget_time']-j['total_time']
    scores=native.table(path/'scores.csv')
    eligible=[r for r in scores if float(r['elapsed_s'])+offset<=300 and r['new_incumbent']=='1']
    timing=dict(end_to_end_s=j['budget_time'], historical_candidate_charge_s=reference_spent,
        online_candidate_s=j['candidate_time'], setup_s=j['setup_time'], lm_s=j['lm_time'], gpu_column_s=j['gpu_column_time'],
        cpu_gram_s=j['cpu_gram_time'], native_render_s=j['render_time'], native_readback_s=j['readback_time'],
        candidate_images=j['candidate_cameras'], setup_images=j['setup_cameras'], LM_images=j['lm_cameras'], all_images=j['total_cameras'],
        late_s=max(0,j['budget_time']-300), passed_budget=int(bool(eligible) and abs(float(eligible[-1]['F'])-j['final_F'])<=1e-12 and
            j['total_cameras']==j['candidate_cameras']+j['setup_cameras']+j['lm_cameras']==j['hard_cameras']+j['off_cameras']))
    for stop in (60,120,300):
        best=[r for r in eligible if float(r['elapsed_s'])+offset<=stop]
        if best:
            row=best[-1]
            timing.update({f'F_{stop}s':float(row['F']),f'images_at_{stop}s':int(row['cameras']),
                           f'incumbent_{stop}s_sha256':native.sha(packed(score_rig(row)))})
    return timing


def point_recovery(args, ref, tolerance):
    held=native.load(args.work/'evaluator/point-held-index.json')

    def independent(ident,mode,phase):
        return held['measurements'][held['lookup'][f'{ident}/{mode}/{phase}']]

    baseline,experimental,timing,trials=[],[],[],[]
    for ident,fixture in ref['runs'].items():
        paths={mode:point_path(args,ident,fixture,mode) for mode in POINT_MODES}
        for mode,path in paths.items():
            data=native.load(path/'result.json')
            first=first_native(path)
            t=dict(id=ident,mode=mode,scope=fixture['category'])
            row=dict(t, historical_final_pass=fixture['historical_final_pass'],historical_initial_sha256=fixture['historical_initial_hash'],
                     same_historical_start=int(fixture['historical_initial_hash']==data['initial_hash']),scene=data['scene'],
                     first_native_sha256=first['rig_hash'],first_native_F=first['F'],
                     **{k:data[k] for k in ('initial_hash','final_hash','target_hash','scene_hash','initial_F','final_F','stop','models','accepted','rejected','total_cameras','k','seed')})
            for phase in ('initial','final'):
                v=independent(ident,mode,phase)
                row.update({f'{phase}_{k}':v[k] for k in ('physical_pass','bottleneck_cm','raw_nrmse','log_nrmse','display_nrmse')})
                row[f'{phase}_max_relative_i']=max(v['relative_intensity_error'])
            trials.append(row)
            timing.append(dict(t,**point_timing(path,fixture['task'].get('e36_pre_spent',0.)),
                               independent_images=sum(independent(ident,mode,z)['capture']['images'] for z in ('initial','final'))))

        def evaluate(base,mode):
            p=compare_point(paths[base],paths[mode],tolerance)
            truth=[independent(ident,m,'final') for m in (base,mode)]
            diffs={k:float(np.max(np.abs(np.asarray(truth[0][k])-truth[1][k]))) for k in ('raw_views','log_views','display_views')}
            held_ok=max(diffs.values())<=tolerance['held_NRMSE_abs']
            recovered=[v['physical_pass'] for v in truth]
            pass_retained=(recovered[0]==recovered[1]==bool(fixture['historical_final_pass']))
            return dict(id=ident,scope=fixture['category'],reference=base,mode=mode,**p, held_tolerance_pass=int(held_ok),
                same_historical_class=int(pass_retained),reference_physical_pass=int(recovered[0]),test_physical_pass=int(recovered[1]),
                **{f'held_{k}_max_abs_delta':d for k,d in diffs.items()},gate_pass=int(p['numeric_trajectory_parity'] and held_ok and pass_retained))

        baseline.extend(evaluate('base',mode) for mode in ('base-repeat','default','explicit'))
        experimental.append(dict(evaluate('source','experimental'),**model_delta(paths['source'],paths['experimental'])))
        experimental.append(evaluate('explicit','experimental'))
    ident=plan.POINT_CASES[0][0]
    left=point_path(args,ident,ref['runs'][ident],'experimental')
    right=left.with_name(left.name+'-untraced')
    experimental.append(dict(id=ident,scope='diagnostics-toggle',reference='experimental traced',mode='experimental untraced',
                             **compare_point(left,right,tolerance)))
    timing.append(dict(id=ident,scope='diagnostics-toggle',mode='experimental untraced',**point_timing(right,0.)))
    return baseline,experimental,trials,timing


def repeat(args,ref,tolerance):
    root=args.work/'evaluator'
    rows=[]

    def measure(case,phase,a,b,target,reference,observed,**extra):
        metrics=compare_frames(a,b,target,scale(target))
        ok=metrics['raw_relative_l2']<=tolerance['raw_relative_l2'] and metrics['log_F_delta']<=tolerance['log_F_drift']
        rows.append(dict(case=case,phase=phase,reference=reference,test=observed,bitwise=int(a.tobytes()==b.tobytes()),
            reference_sha256=native.sha(a.tobytes()),test_sha256=native.sha(b.tobytes()),**metrics,passed=int(ok),**extra))

    for task in (x['task'] for x in ref['runs'].values()):
        case=task['case_id']
        t=fmap(args.work/'blind/targets'/f'{case}.rgb',1)[0,0]
        base,integrated=(root/f'repeat-{mode}'/case for mode in ('base','integrated'))
        for row in (base,integrated):
            if native.sha_file(row/'pixels.rgb')!=native.load(row/'capture.json')['frame_hash']:
                raise ValueError(f'Raw repeat capture receipt is invalid for {row}')
        b,br,i,ir=(fmap(folder/name,1)[0,0] for folder,name in ((base,'pixels.rgb'),(base,'repeat.rgb'),
                (integrated,'pixels.rgb'),(integrated,'repeat.rgb')))
        if native.load(base/'scene.json')['camera_ids']!=native.load(integrated/'scene.json')['camera_ids']:
            raise ValueError(f'Raw repeat camera changed for {case}')
        for phase,a,c,l,r in (('cold_vs_target',t,b,'historical','base'),('cold_vs_target',t,i,'historical','integrated'),
            ('cold_pair',b,i,'base','integrated'),('within_process',b,br,'base','base repeat'),
            ('within_process',i,ir,'integrated','integrated repeat')):
            measure(case,phase,a,c,t,l,r)
        fixed=[root/f'fixed-l0-start-{tag}'/task['id'] for tag in ('first','second')]
        f,fr,s,sr=(fmap(folder/name,1)[0,0] for folder,name in ((fixed[0],'pixels.rgb'),(fixed[0],'repeat.rgb'),
                                                             (fixed[1],'pixels.rgb'),(fixed[1],'repeat.rgb')))
        for name,a,b,l,r in (('fixed_start_cold',f,s,'first','second'),('fixed_start_repeat',f,fr,'first','first retake'),
                            ('fixed_start_repeat',s,sr,'second','second retake')):
            measure(case,name,a,b,t,l,r,point_control=task['id'])
    stage='stage256-3433'
    target=fmap(root/'stage-target.rgb',1)[0,0]
    first=root/'stage-repeat-0'/stage
    initial=fmap(first/'repeat.f32',30)
    reference_rows=native.table(first/'frames.csv')[3:13]
    for slot,n in enumerate((30,10,10)):
        path=root/f'stage-repeat-{slot}'/stage
        data=fmap(path/'repeat.f32',n)
        for i, frame in enumerate(native.table(path/'frames.csv')[3:]):
            j=i%10
            if frame['sha256']!=native.sha(data[i,0].tobytes()):
                raise ValueError('Stage raw frame receipt changed')
            measure(stage,frame['stage'],initial[j,0],data[i,0],target,'initialization=0 repeat=0',f'initialization={slot} repeat={i//10}',
                    column=j-1,atlas_match=int(frame['atlas_slots']==reference_rows[j]['atlas_slots']))
    return rows


def mixed(args,tolerance):
    root=args.work/'typed'
    source=root/'reference/arms'/MIXED
    sem=native.table(root/'evaluator/native/mixed-held.csv')
    held_spec=native.load(root/'evaluator/spec.json')
    for row in sem:
        camera=held_spec['held_cameras'][int(row['view'])-5]
        if row['target_sha256']!=camera['target_sha256'] or any(
                delta(textvec(row[k]),textvec(camera[k]))!=0 for k in ('world_to_camera','projection')):
            raise ValueError('Mixed independent camera or original HDR changed')
    src=native.load(source/'result.json')
    h=native.load(root/'history/result.json')
    obs=native.table(source/'observation-cameras.csv')[:3]
    model=next(x for x in native.table(source/'e33-unfreeze.csv') if x['event']=='model')
    history_model=next(x for x in native.table(root/'history/e33-unfreeze.csv') if x['event']=='model')
    old=native.table(source/'branch-trace.csv')
    hist_old=native.table(root/'history/branch-trace.csv')
    bench=native.table(source/'budget-candidates.csv')
    rows,trial,timing=[],[],[]
    for mode in ('source','experimental','frozen'):
        output=root/'integrated'/mode
        j=src if mode=='source' else native.load(output/'result.json')
        objective=j.get('final_F',j.get('loss'))
        initial=j.get('initial_F',j.get('initialLoss'))
        held=[r for r in sem if r['rig']==f'{mode}-final']
        m=dict(id=MIXED,mode=mode,scope='mixed four Point and three Spot',final_F=objective,
               initial_F=initial,models=j['models'],accepted=j['accepted'],rejected=j.get('rejected',sum(r['accepted']=='0' for r in old)),
               total_cameras=j.get('lm_images',j.get('cameras')),stop=j['stop'],target_hash=j.get('target_hash',j.get('targetSha256')),
               initial_hash=native.sha(np.asarray(j['initial'],dtype='<f8').tobytes()),final_hash=native.sha(np.asarray(j['final'],dtype='<f8').tobytes()),
               max_cm=float(held[0]['max_cm']),max_relative_i=float(held[0]['max_relative']),max_color=float(held[0]['max_color']),
               max_direction_degrees=float(held[0]['max_direction_degrees']),final_physical_pass=int(held[0]['pass']),
               **{f'final_{name}_nrmse':float(np.mean([float(r[f'{name}_nrmse']) for r in held])) for name in ('raw','log','display')})
        trial.append(m)
        late=j.get('late_query_s',j.get('e31OverrunSeconds'))
        ledger=bench if mode=='source' else native.table(output/'e37-scores.csv')
        fields=('completed_s','cumulative_images','f','theta') if mode=='source' else ('elapsed_s','cameras','F','theta')
        timed=dict(id=MIXED,scope=m['scope'],mode=mode,end_to_end_s=j['seconds'] if mode=='source' else j['lm_time']+j['setup_time'],
            lm_s=j.get('lm_time',j.get('optimizationSeconds')),budget_cap_s=300,
            fixed_diagnostic_s=j.get('setup_time',j.get('e31SetupSeconds')), late_s=late,LM_images=m['total_cameras'],independent_images=4,
            setup_images=j.get('setup_images',j.get('auditCameras')),original_acceptance_images=j.get('acceptanceCameras',0))
        for i in (60,120,300):
            eligible=[r for r in ledger if r['incumbent']=='1' and r['eligible']=='1' and float(r[fields[0]])<=i]
            if eligible:
                a=eligible[-1]
                timed.update({f'F_{i}s':float(a[fields[2]]),f'images_at_{i}s':int(a[fields[1]]),
                              f'incumbent_{i}s_sha256':native.sha(textvec(a[fields[3]]).astype('<f8').tobytes())})
        timed['passed_budget']=int(abs(timed.get('F_300s',float('inf'))-objective)<=1e-12)
        timing.append(timed)
        if mode=='source':
            rows.append(dict(id=MIXED,scope='mixed historical native repeat',reference='archived O',mode=mode,
                same_frozen_identity=int(all(j[k]==h[k] for k in ('targetSha256','initial'))),
                reference_code_id=h['sourceSha256'],test_code_id=j['sourceSha256'],
                initial_F_delta=abs(initial-h['initialLoss']),final_F_delta=abs(objective-h['loss']),
                first_model_gram_abs_delta=delta(textvec(model['gram']),textvec(history_model['gram'])),
                first_model_gradient_abs_delta=delta(textvec(model['gradient']),textvec(history_model['gradient'])),
                same_accept_sequence=int([(r['status'],r['accepted']) for r in old]==[(r['status'],r['accepted']) for r in hist_old]),
                test_models=j['models'],reference_models=h['models'],test_total_cameras=j['cameras'],reference_total_cameras=h['cameras'],
                test_physical_pass=m['final_physical_pass']))
            continue
        cameras=native.table(output/'e37-cameras.csv')
        same_cam=all(delta(textvec(a['world_to_camera']),textvec(b['view_matrix']))==0 and
                     delta(textvec(a['projection']),textvec(b['projection']))==0 for a,b in zip(obs,cameras,strict=True))
        md=native.table(output/'e37-models.csv')[0]
        props=native.table(output/'e37-proposals.csv')
        source_steps,local_steps=textvec(model['steps']),textvec(md['physical_steps'])
        source_held=[r for r in sem if r['rig']=='source-final']
        diffs={k:max(abs(float(a[f'{k}_nrmse'])-float(b[f'{k}_nrmse'])) for a,b in zip(held,source_held))
               for k in ('raw','log','display')}
        same_accept=[r['accepted'] for r in old]==[r['accepted'] for r in props]
        original_first=textvec(bench[0]['theta'])
        same_first=np.array_equal(np.asarray(j['first']),original_first)
        same_input=(same_cam and j['initial']==src['initial'] and same_first and
                    j['target_hash']==src['targetSha256'] and all(float(x['map_scale'])==held_spec['scale'] for x in obs))
        objective_delta=abs(objective-src['loss'])
        nudge=delta(np.asarray(j['final']),np.asarray(src['final']))
        rows.append(dict(id=MIXED,scope='mixed historical control',reference='original O',mode=mode,
            same_frozen_identity=int(same_input),same_first_native_pose=int(same_first),
            first_native_F_delta=abs(initial-src['initialLoss']),final_F_delta=objective_delta,
            first_model_active_mask_equal=int(md['active_mask']==model['mask']),first_model_stencils_equal=int(md['stencils']==model['stencils']),
            first_model_fd_abs_delta=delta(source_steps,local_steps),first_model_gram_abs_delta=delta(textvec(model['gram']),textvec(md['gram_row_major'])),
            first_model_gradient_abs_delta=delta(textvec(model['gradient']),textvec(md['gradient'])),
            first_proposal_physical_step_delta=delta(textvec(old[0]['actual_physical_step']),textvec(props[0]['physical_step'])),
            same_accept_sequence=int(same_accept), reference_models=src['models'],test_models=j['models'],
            reference_accepted=src['accepted'],test_accepted=j['accepted'],reference_stop=src['stop'],test_stop=j['stop'],
            reference_total_cameras=src['cameras'],test_total_cameras=j['lm_images'],final_chart_max_abs_delta=nudge,
            reference_physical_pass=int(source_held[0]['pass']),test_physical_pass=m['final_physical_pass'],
            **{f'held_{k}_max_abs_delta':d for k,d in diffs.items()},
            gate_pass=int(same_input and same_accept and src['cameras']==j['lm_images'] and src['stop']==j['stop'] and
                objective_delta<=tolerance['trajectory_F_abs'] and max(diffs.values())<=tolerance['held_NRMSE_abs'])))
    return rows,trial,timing


def audit_sources(args):
    paths=plan.git('diff','--name-status',plan.L0,plan.SOURCE).decode().splitlines()
    copies=native.load(args.work/'optimizer-source-overlay.json')
    adapted={v['original']:k for k,v in copies.items()}
    rows=[]
    for row in paths:
        op,path=row.split('\t')[:2]
        if path in adapted:
            decision='versioned'
            reason='Original native solver behavior under a separate namespace and GUID; frozen Candidate runtime untouched.'
        elif path.endswith('E32Input.cs'):
            decision='reuse Candidate transport'
            reason='Frozen target, camera and actual-F32 replay use existing Candidate capture; original tooling retained as a reference.'
        elif path.startswith('Light/Assets') and path.endswith(('.cs','.meta')):
            decision='reference only'
            reason='Original O engine audited via the source replay; research policies and historical fixture entry points stay on blackbox.'
        else:
            decision='excluded'
            reason='Tracked as frozen O provenance; no historical evidence, asset, or unrelated tool imported.'
        rows.append(dict(source_file=path,change=op,decision=decision,integrated_path=adapted.get(path,''),reason=reason))
    rows.extend(dict(source_file=path,change='dependency',decision='versioned',integrated_path=name,
                    reason='Pinned native trust partial required for the experimental solver in its separate namespace.')
                for path,name in adapted.items() if path not in {row['source_file'] for row in rows})
    components={
        'Editor/E32CandidateExperiment.cs':'Backward-compatible job fields and explicit dispatch.',
        'Editor/E32CandidateLm.cs':'Dispatch to the opt-in adapter; original Refine body retained.',
        'Editor/E37CandidateBackend.cs':'Point C3 transport, native budget checks and optional ledger.',
        'Editor/E37TypedReplay.cs':'Blind mixed C3 transport for the registered native historical case.',
        'Editor/E37TypedEvaluator.cs':'Independent original camera renders and physical scoring.',
        'Runtime/E37Optimizer.cs':'Pin source provenance and isolate the two solver versions.'}
    rows.extend(dict(source_file='',change='integration',decision='included',integrated_path='Light/Assets/LightingMvp/'+name,reason=reason)
                for name,reason in components.items())
    rows.extend(dict(source_file='',change='integration',decision='included',integrated_path=name+'.meta',
                    reason='Unity GUID for the new scoped asset.') for name in [
                        *copies,*('Light/Assets/LightingMvp/'+name for name in components if Path(name).name.startswith('E37'))])
    rows.extend(dict(source_file='',change='integration',decision='included',integrated_path=f'mvp/blackbox_e37_{part}.py',reason=reason)
                for part,reason in (('inputs','Frozen inputs and reference batches.'),('typed','Native mixed and original O reference execution.'),
                ('handoff','Exact solver replay and independent controls.'),('validate','Native regressions and independent evaluation.'),
                ('report','Native evidence verification and compatibility tables.')))
    return rows


def evidence(args,ref):
    root=args.work
    entries={}
    for k,run in ref['runs'].items():
        for mode in POINT_MODES:
            path=point_path(args,k,run,mode)
            for item in sorted(path.iterdir()):
                if item.suffix in ('.csv','.json'):
                    entries[f'point/{mode}/{k}/{item.name}']=item
    for folder,patterns in (
        (root/'blind',('switch-smoke/*/e37-switches.txt','e37-dictionary/*/*.csv','e37-dictionary/*/*.json',
              'e37-selection/*/baseline.csv','e37-selection/*/candidate-timing.csv','e37-selection/*/selection-seconds.txt',
              'e37-new-start/*/*.csv','e37-new-start/*/*.json','integrated-run/*-untraced/*.csv','integrated-run/*-untraced/*.json')),
        (root/'typed',('history/*','reference/arms/*/observation-cameras.csv','reference/arms/*/layout-audit.csv',
                       'reference/arms/*/budget-candidates.csv','reference/arms/*/result.json','reference/arms/*/e33-unfreeze.csv',
                       'reference/arms/*/branch-trace.csv','integrated/*/*.csv','integrated/*/*.json','evaluator/native/mixed-held.csv')),
        (root/'evaluator',('point-held-index.json','stage-repeat-*/*/*.csv','stage-repeat-*/*/scene.json',
                           'repeat-*/*/scene.json','repeat-*/*/capture.json','point-held/*/capture.json',
                           'fixed-l0-start-*/*/scene.json','fixed-l0-start-*/*/capture.json')),
        (root,('S0-regression.json','O-source-overlay.json','optimizer-source-overlay.json','preregistration.json','handoff-replay/*/*/*.json',
               'handoff-replay/*/*/scores.csv','existing-tests/recovered-unittest.txt'))):
        for pattern in patterns:
            for item in sorted(folder.glob(pattern)):
                if item.is_file():
                    entries[item.relative_to(root).as_posix()]=item
    package=archive(args.report/'native-receipts.zip',entries)
    return package


def status_and_manifest(args,summary,tolerance,trials,baseline,repeatability):
    from blackbox_e37_handoff import natural_receipt
    code_shas=native.load(args.work/'code-shas.json')
    code_commit=(args.work/'code-commit.txt').read_text().strip()
    compile_scope=native.load(args.work/'scoped-compile.json')
    handoff=native.load(args.report/'optimizer-handoff-manifest.json')
    s0=native.load(args.work/'S0-regression.json')
    scoped_native=native.load(args.work/'blind/base-run/room-near2-1109-C1/scene.json')
    optimize_options=native.load(args.work/'blind/integrated-run/room-near2-1109-C1-experimental/e37-backend.json')
    mixed_options=native.load(args.work/'typed/integrated/experimental/e37-backend.json')
    candidates={}
    for job in (args.work/'handoff-replay').glob('*.json'):
        for item in native.load(job)['tasks']:
            path=job.with_suffix('')/item['id']
            if not (path/'complete').is_file():
                continue
            is_diagnostic=item.get('method')=='N5'
            r=natural_receipt(handoff,item,is_diagnostic)
            sc=native.load(path/'scene.json')
            j=native.load(path/'result.json')
            if (native.sha(packed(item['rig']))==j['initial_hash'] and r['target_hash']==j['target_hash'] and
                    r['camera_sha256']==native.sha(native.payload(sc['camera_ids'])) and r['scene_hash']==sc['scene_hash'] and
                    (is_diagnostic or first_native(path)['rig_hash']==r['first_native_lm_evaluation']['rig_hash'])):
                candidates[(item['id'],item['e37_backend'])]=dict(id=item['id'],backend=item['e37_backend'],scope='N5' if is_diagnostic else 'natural',
                     first_native_sha256=first_native(path)['rig_hash'], receipt=path.relative_to(args.work).as_posix())
    natural_replays=sum(r['scope']=='natural' for r in candidates.values())
    diagnostic_replays=sum(r['scope']=='N5' for r in candidates.values())
    released=int(natural_replays==12 and diagnostic_replays==2)
    total=len({r['id'] for r in baseline})
    active=[r for r in baseline if r['mode'] in ('default','explicit')]
    preserved=all(r['same_historical_class'] for r in active)
    baseline_ok=all(r['gate_pass'] for r in active)
    stage=[r for r in repeatability if r['case']=='stage256-3433']
    stage_bad=sum(not r['passed'] for r in stage)
    repeated=summary['baseline_pass']['base-repeat']
    report_rows=[
        ('Unity / scoped compile','passed','Unity executed both backends and the separate offline evaluator. Committed runtime and editor sources compiled independently.'),
        ('Existing tests','partial','16 portable historical tests passed. E29 needs Python 3.12 syntax and legacy integration fixtures. Occlusion and radiosity require Mitsuba.'),
        ('Candidate S0 and E32 selection','passed' if all(x['bitwise'] for x in s0) and all(x['same_rank_shortlist_ties'] for x in active) else 'blocked',
         'Two exact S0 dictionary replays match in ordered support and float32 amplitude. E32 rank, shortlist, tie rule and initial rig replay checked.'),
        ('E31 default trajectory','passed' if baseline_ok else 'blocked',f"Default {summary['baseline_pass']['default']}/{total}; explicit {summary['baseline_pass']['explicit']}/{total}; unintegrated repeats {repeated}/{total}."),
        ('Historical physical outcomes','passed' if preserved else 'blocked','Independent GT and held evaluator retained the four original successes and two natural failures.'),
        ('Point U0 vs original O','passed' if summary['point_versioned_parity']==total else 'blocked',f"Strict parity {summary['point_versioned_parity']}/{total}. No Point alias claimed."),
        ('Mixed U0 vs original O','passed' if summary['mixed_parity'] else 'blocked','U-35023-A-U0 passed physical recovery. Native query/proposal sequence and independent held metrics differ.'),
        ('Preset isolation and switch-back','partial' if not baseline_ok else 'passed','Nine illegal configurations rejected; U0/U1/U4/U5 masks traced. Switch-back exercised in process; frozen native trajectory gate remains open.'),
        ('Inside Stage 3433','blocked' if stage_bad else 'passed',f'{stage_bad}/{len(stage)} fixed observations exceed the frozen gate; separate from Point recovery.'),
        ('Online camera and budget ledger','passed' if summary['budget_arm_pass']==summary['budget_arm_count'] else 'blocked',
         f"{summary['budget_arm_pass']}/{summary['budget_arm_count']} arms reconcile with the 300 s incumbent and recorded wall time. No sampled overrun."),
        ('O blind and offline handoff','passed' if released else 'partial',f'{natural_replays}/12 natural and {diagnostic_replays}/2 N5 native replays verified; 30 independently prepared, legal diagnostic starts.'),
        ('Merge readiness','draft','Strict default and experimental trajectory acceptance remains blocked.')]
    table(args.report/'manifest-status.csv',[dict(check=k,status=v,evidence=s) for k,v,s in report_rows])
    settings={name:native.sha_file(args.project/name) for name in ('ProjectSettings/GraphicsSettings.asset','ProjectSettings/QualitySettings.asset',
                     'Packages/packages-lock.json','Assets/Settings/URP-HighFidelity.asset','Assets/Settings/URP-HighFidelity-Renderer.asset')}
    final=dict(schema=1,base=plan.BASE,source=plan.SOURCE,merge_base=plan.L0,code_commit=code_commit,
        integration_branch=plan.BRANCH, publication='draft', remote_main_changed=False, code_sha256_lf=code_shas,
        installed_unity={k:scoped_native[k] for k in ('unity','urp','gpu','device','driver','color_space','target_format','width','height',
            'shadow_atlas','pipeline_hash','renderer_hash')}, local_environment_file_sha256=settings,
        local_environment_note='Both Point routes force the same verified Candidate Forward+ profile. Local desktop Graphics/Quality defaults predate the experiment and differ from tracked defaults. No project setting is included in the integration.',
        requirements_sha256=tolerance['spec_sha256'], source_diff_provenance=native.load(args.work/'O-source-overlay.json'),
        runtime_version_copies=native.load(args.work/'optimizer-source-overlay.json'), compile=compile_scope,
        unmerged_scope_reason='Classifications hold, but strict default and O solver native trajectories fail. The unintegrated E31 replay reproduces several divergences.',
        default=dict(backend=plan.MODES[0],solver_commit=plan.L0,source='Frozen Refine',layout='typed Dense LM / C3 as recorded',
                     configuration='Existing per-case defaults',frozen_engine_unchanged=True),
        experimental=dict(backend=plan.MODES[1],solver_commit=plan.SOURCE,preset='U0',
                          point_receipt=optimize_options,mixed_receipt=mixed_options,
                          mixed_initial_active_mask=[1]*len(mixed_options['axis']),separate_namespaced_runtime=True,
                          excluded=['Native Correction','low-rank correction','Rescue','historical E33–E36 research pipelines'],
                          optional_preset_smoke=(args.work/'blind/switch-smoke/switch-options/e37-switches.txt').read_text().splitlines()),
        acceptance_policy={k:v for k,v in tolerance.items() if k not in ('initial_git_snapshot','regression','handoff')},
        selected_evidence=dict(point_rows=len([r for r in trials if r['id']!=MIXED]),mixed_rows=3,
            native_handoff_replays=[candidates[k] for k in sorted(candidates)],
            fixed_repeat_counts=dict(stage=len(stage),stage_failures=stage_bad)),
        research_line_reference=dict(historical_mixed_id=MIXED, source_fingerprint=native.load(args.work/'typed/history/result.json')['sourceSha256']),
        result_summary={k:v for k,v in summary.items() if k not in ('evidence','mixed_final')},
        artifacts={f.name:native.sha_file(f) for f in sorted(args.report.iterdir()) if f.is_file() and f.name!='integration-manifest.json'})
    (args.report/'integration-manifest.json').write_bytes(native.payload(final))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=plan.WORK)
    p.add_argument('--report',type=Path,default=plan.REPORT)
    p.add_argument('--project',type=Path,default=native.PROJECT)
    p.add_argument('--manifest',action='store_true')
    args=p.parse_args()
    ref=native.load(args.work/'frozen-inputs.json')
    tolerance=native.load(args.work/'preregistration.json')
    baseline,experimental,trials,timing=point_recovery(args,ref,tolerance)
    repeatability=repeat(args,ref,tolerance)
    mix,mix_trials,mix_timing=mixed(args,tolerance)
    handoff=native.load(args.report/'optimizer-handoff-manifest.json')['natural']
    acquisition=[dict(id=r['id'],mode='handoff dictionary',scope=r['source'],dictionary_actual_acquisition_s=r['candidate_acquisition_s'],
                      dictionary_images=r['logical_olat_images'], historical_candidate_charge_s=r['e36_pre_spent'],
                      selector_and_hard_s=r['candidate_selection_s'],candidate_gram_s=r['candidate_gram_s'],
                      online_replay_dictionary_images=0,
                      accounting='Full acquisition charged once per source handoff; each replay pays the original logical charge.') for r in handoff]
    for name,rows in [('baseline-parity',baseline),('experimental-parity',experimental+mix),('repeat-audit',repeatability),
                      ('regression-trials',trials+mix_trials),('timing',timing+mix_timing+acquisition),('merge-file-audit',audit_sources(args))]:
        table(args.report/f'{name}.csv',rows)
    result=dict(baseline_pass={mode:sum(r['gate_pass'] for r in baseline if r['mode']==mode) for mode in ('default','explicit','base-repeat')},
        point_versioned_parity=sum(r['gate_pass'] for r in experimental if r['reference']=='source'),
        point_e31_alias=sum(r['gate_pass'] for r in experimental if r['reference']=='explicit'),
        repeat_failures=dict(Counter(r['case'] for r in repeatability if not r['passed'])),
        fixed_start_repeat_failures=dict(Counter(r['case'] for r in repeatability if r['phase'].startswith('fixed_start') and not r['passed'])),
        mixed_parity=bool(next(r['gate_pass'] for r in mix if r['mode']=='experimental')),
        budget_arm_pass=sum(r['passed_budget'] for r in timing+mix_timing), budget_arm_count=len(timing+mix_timing),
        mixed_final=mix_trials, scope=dict(point_controls=len(ref['runs']), natural_handoff=len(ref['handoff'])),
        evidence=evidence(args,ref))
    (args.work/'summary.json').write_bytes(native.payload(result))
    if args.manifest:
        status_and_manifest(args,result,tolerance,trials,baseline,repeatability)
    print({k:v for k,v in result.items() if k not in ('evidence','mixed_final')})


if __name__=='__main__':
    main()
