"""Publish or replay the exact E37 natural Point starts and their independent controls."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

import blackbox_e32c as native
from blackbox_e32c_metrics import bottleneck, distance, errors, rig_hash, xyz
from blackbox_e34c import put
from blackbox_e36c_sparse import nearest_support
import blackbox_e37_inputs as plan


def packed(rig):
    return np.asarray([(*xyz(lamp), lamp['intensity']) for lamp in rig], dtype='<f4').tobytes()


def decode_rig(data):
    return [native.lamp([float(v) for v in row[:3]], float(row[3]))
            for row in np.frombuffer(data, dtype='<f4').reshape(-1, 4)]


def score_rig(row):
    return decode_rig(np.asarray(row['rig_xyzI'].split(';'), dtype='<f4').tobytes())


def first_native(path):
    row = next(r for r in native.table(path/'scores.csv') if r['stage'] == 'lm_initial')
    physical = packed(score_rig(row))
    return dict(F=float(row['F']), rig_hash=native.sha(physical), xyzI_f32le_hex=physical.hex())


def pool_rows(path):
    rows = native.table(path)
    if [int(r['index']) for r in rows] != list(range(len(rows))):
        raise ValueError(f'Candidate pool indices are inconsistent in {path}')
    return np.asarray([[float(r[k]) for k in 'xyz'] for r in rows], dtype='<f4')


def new_start(args, handoff):
    directory = args.work/'blind'
    task = handoff['room-3337']['task']
    key = 'room-3337'
    job = dict(plan.public_scope(task), id=key, pool_size=256)
    dictionary = native.call(args, directory, 'e37-dictionary', 'e36-dictionary', [job])/key
    path = directory/'pools'/f'{key}.csv'
    put(path, (dictionary/'pool.csv').read_bytes())
    pool = pool_rows(path)
    selection = dict(job, pool_override=[dict(zip('xyz', map(float, p))) for p in pool],
                     selector='S0', generator='G0', e36_dictionary_batch='e37-dictionary', e36_dictionary_key=key)
    s0 = native.call(args, directory, 'e37-selection', 'e37-s0', [selection])/key
    rows = native.table(s0/'baseline.csv')
    ids = [int(row['id']) for row in rows]
    rig = [native.lamp([float(x) for x in pool[i]], float(row['intensity'])) for i,row in zip(ids,rows)]
    capture = native.load(dictionary/'capture.json')
    selection_seconds = float((s0/'selection-seconds.txt').read_text())
    if selection_seconds <= 0:
        raise ValueError(f'Missing native selector wall-clock receipt in {s0}')
    candidate_seconds = capture['acquisition_s'] + selection_seconds
    real_task = dict(task, rig=rig, e36_pre_spent=candidate_seconds)
    l0 = native.call(args, directory, 'e37-new-start', 'e36-l0', [real_task])/task['id']
    res = native.load(l0/'result.json')
    if rig_hash(rig) != res['initial_hash']:
        raise ValueError('Room 3337 native S0 output differs from its actual L0 handoff')
    meta = native.load(l0/'scene.json')
    start = dict(candidate_position_ids=ids, first_native_lm_evaluation=first_native(l0),
                 initial_train_F=res['initial_F'], initial_hash=res['initial_hash'],
                 initial_xyzI_f32le_hex=packed(rig).hex(), camera_matrices=meta['camera_ids'],
                 candidate_acquisition_s=capture['acquisition_s'], candidate_selection_s=selection_seconds,
                 e36_pre_spent=candidate_seconds, logical_dictionary_setup=capture['setup_images'],
                 logical_olat_images=capture['images']-capture['setup_images'])
    return dict(task=real_task, start=start, version='E37', source_id=task['id'])


def natural(args, ref):
    handoff = ref['handoff']
    handoff['room-3337'] = new_start(args, handoff)
    tasks, records = [], []
    for scene,seed,_,_ in plan.HANDOFF:
        key = f'{scene}-{seed}'
        fixture = handoff[key]
        task, start = fixture['task'], fixture['start']
        path = args.work/'blind/pools'/f'{key}.csv'
        pool = pool_rows(path)
        ids = start.get('candidate_position_ids', start.get('selected_pool_indices'))
        rig = start.get('rig_native_parameters', task['rig'])
        rig_bytes = packed(rig)
        p = np.frombuffer(rig_bytes, dtype='<f4').reshape(-1, 4)[:,:3]
        if (len(set(ids)) != task['k'] or not np.array_equal(p, pool[ids]) or packed(task['rig']) != rig_bytes
                or native.sha(rig_bytes) != start['initial_hash'] or rig_bytes.hex() != start['initial_xyzI_f32le_hex']):
            raise ValueError(f'Unverified support or physical handoff for {key}')
        first = start['first_native_lm_evaluation']
        after = bytes.fromhex(first['xyzI_f32le_hex'])
        if native.sha(after) != first['rig_hash'] or len(after) != len(rig_bytes):
            raise ValueError(f'Unverified first native draw for {key}')
        diff = np.abs(np.frombuffer(after, dtype='<f4').reshape(-1,4)-np.frombuffer(rig_bytes,dtype='<f4').reshape(-1,4))
        matrices = start.get('camera_matrices', start.get('native_camera_matrices'))
        e33 = fixture['version'] == 'E33'
        run = dict(task, id=key, e36_pre_spent=start['setup_time']+start['candidate_time'] if e33 else start['e36_pre_spent'],
                   e36_scales=[start['log_p90']] if e33 else task['e36_scales'])
        tasks.append(run)
        records.append(dict(plan.public_scope(run), source=fixture['version']+'-C', source_id=fixture['source_id'],
            renderer='D3D11 Forward+', lamp_type='Point', lamp_count=7, color_linear_rgb=[1,1,1], point_range_m=9,
            pool=f'pools/{path.name}', pool_sha256=native.sha_file(path), pool_size=len(pool),
            candidate_position_ids=ids, rig_native_parameters=decode_rig(rig_bytes), default_backend=plan.MODES[0],
            initial_hash=start['initial_hash'], initial_xyzI_f32le_hex=rig_bytes.hex(), pre_L0_train_Hard_F=start['initial_train_F'],
            first_native_lm_evaluation=dict(first, max_position_component_delta_m=float(diff[:,:3].max()),
                                            max_intensity_delta=float(diff[:,3].max())),
            camera_matrices=matrices, camera_sha256=native.sha(native.payload(matrices)), scales=run['e36_scales'],
            target=f'targets/{run["case_id"]}.rgb', budget_300_s=300, e36_pre_spent=run['e36_pre_spent'],
            candidate_acquisition_s=start.get('candidate_acquisition_s', start.get('candidate_time')),
            candidate_selection_s=start.get('candidate_selection_s', start.get('candidate_optimizer_s')),
            candidate_gram_s=start.get('candidate_gram_s'), logical_olat_images=start.get('logical_olat_images', len(pool)),
            exact_handoff_verified=True))
    return tasks,records


def jitter(truth, seed, kind):
    rng = np.random.default_rng(seed)
    displacement = .10 if kind == 'N1' else .01
    out = []
    for direction in rng.normal(size=(64,len(truth),3)):
        direction /= np.linalg.norm(direction,axis=1,keepdims=True)
        out.append(dict(lamps=[native.lamp(list(map(float, xyz(l)+displacement*d)),l['intensity'])
                              for l,d in zip(truth,direction)]))
    return out


def physical(truth, rig):
    result = errors(truth, rig)
    cm, assignment = bottleneck(result['distance'])
    return dict(bottleneck_cm=cm, bottleneck_assignment=assignment, hungarian_assignment=result['assignment'].tolist(),
        cm=result['position_cm'].tolist(), relative_intensity_error=result['relative_i'].tolist(),
        jointly_passing_lamps=result['joint_count'], physical_pass=bool(result['passed']))


def controls(args, tasks, records, truth):
    evaluator = args.work/'evaluator'
    jitters=[]
    for scene in ('room','complex'):
        task=next(t for t in tasks if t['scene']==scene)
        for kind in ('N1','N5'):
            ident=f'{scene}-{kind}'
            seed=(37901 if scene=='room' else 37903)+(5 if kind=='N5' else 1)
            jitters.append(dict(plan.public_scope(task),id=ident,rig_options=jitter(truth[task['case_id']],seed,kind)))
    jitter_out=native.call(args,evaluator,'N1-N5-legality','capture',jitters)
    output, evaluation, checks = [], [], []
    for task,record in zip(tasks,records):
        gt=truth[task['case_id']]
        pool=pool_rows(args.work/'blind'/record['pool'])
        ids,_,_=nearest_support(gt,pool)
        n2=[native.lamp(list(map(float,pool[i])),gt[j]['intensity']) for j,i in enumerate(ids)]
        order,_,_=nearest_support(gt,[xyz(lamp) for lamp in task['rig']])
        n4=[dict(lamp) for lamp in task['rig']]
        for j,i in enumerate(order):
            n4[i]['intensity']=gt[j]['intensity']
        methods={'N1':native.load(jitter_out/f'{task["scene"]}-N1'/'rig.json')['lamps'], 'N2':n2, 'N3':task['rig'], 'N4':n4,
                 'N5':native.load(jitter_out/f'{task["scene"]}-N5'/'rig.json')['lamps']}
        for kind,rig in methods.items():
            row=dict(task,id=f'{task["id"]}-{kind}',method=kind,rig=decode_rig(packed(rig)),
                     e36_pre_spent=task['e36_pre_spent'] if kind=='N3' else 0.)
            if kind=='N5' and not physical(gt,row['rig'])['physical_pass']:
                raise ValueError(f'N5 is not already physically passing: {task["id"]}')
            output.append(row)
            checks.append({k:v for k,v in row.items() if k not in ('e36_pre_spent','e36_scales')})
            evaluation.append(dict(id=row['id'], case_id=task['case_id'], natural_id=task['id'], initialization=kind,
                rig_hash=rig_hash(row['rig']), initial_xyzI_f32le_hex=packed(rig).hex(),
                support_ids=ids.tolist() if kind=='N2' else record['candidate_position_ids'] if kind in ('N3','N4') else None,
                **physical(gt,row['rig'])))
    captured=native.call(args,evaluator,'N1-N5-frames','e36-frame',checks)
    for row in evaluation:
        row['native_probe']=native.load(captured/row['id']/'capture.json')
    return output,evaluation


def archive(path, entries):
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,value in sorted(entries.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,value.read_bytes() if isinstance(value,Path) else value)
    with zipfile.ZipFile(path) as z:
        if (bad:=z.testzip()) is not None:
            raise ValueError(f'Invalid archive member {bad}')
        members={name:native.sha(z.read(name)) for name in z.namelist()}
    return dict(sha256=native.sha_file(path), bytes=path.stat().st_size, members=members)


def package(args):
    ref,truth=plan.prepare(args)
    tasks,records=natural(args,ref)
    diagnostic,checks=controls(args,tasks,records,truth)
    blind={'l0-replay.json':native.payload(dict(role='e36-l0',tasks=tasks)),
           'optimizer-starts.jsonl':''.join(json.dumps(x,sort_keys=True)+'\n' for x in records).encode()}
    for r in records:
        for path in (r['pool'],r['target']):
            blind[path]=args.work/'blind'/path
    cases=sorted({x['case_id'] for x in tasks})
    separate={'gt.json':native.payload({k:truth[k] for k in cases}), 'measurements.json':native.payload(checks),
              'target-map.json':native.payload({k:dict(train=next(t['target_hash'] for t in tasks if t['case_id']==k),
                                                        held=ref['held'][k]) for k in cases}),
              'diagnostic-l0-replay.json':native.payload(dict(role='e36-l0',tasks=diagnostic))}
    for key in cases:
        for f in (args.work/'evaluator/held'/key).iterdir():
            separate[f'held/{key}/{f.name}']=f
    for filename in ('training.rgb','experimental.json','frozen.json'):
        p=args.work/'typed/blind'/filename
        if p.is_file():
            blind[f'mixed/{filename}']=p
    for filename in ('held.rgb','spec.json'):
        p=args.work/'typed/evaluator'/filename
        if p.is_file():
            separate[f'mixed/{filename}']=p
    catalogs={}
    for name,entries in (('optimizer-blind-handoff.zip',blind),('independent-evaluator.zip',separate)):
        catalogs[name]=archive(args.report/name,entries)
    args.report.mkdir(parents=True,exist_ok=True)
    (args.report/'optimizer-handoff-manifest.json').write_bytes(native.payload(dict(schema=1,base=plan.BASE,source=plan.SOURCE,
        backends=list(plan.MODES), budgets=[60,120,300], natural=records, diagnostics=30, packs=catalogs)))
    print(f'Packaged {len(tasks)} exact natural starts and {len(diagnostic)} verified offline controls.',flush=True)


def replay(args):
    path=args.pack or args.report/'optimizer-blind-handoff.zip'
    manifest=native.load(args.report/'optimizer-handoff-manifest.json')
    if native.sha_file(path)!=manifest['packs']['optimizer-blind-handoff.zip']['sha256']:
        raise ValueError('Unexpected blind handoff archive SHA-256')
    diagnostic=getattr(args,'diagnostic_pack',None)
    if diagnostic:
        if native.sha_file(diagnostic)!=manifest['packs']['independent-evaluator.zip']['sha256']:
            raise ValueError('Unexpected independent evaluator archive SHA-256')
        with zipfile.ZipFile(diagnostic) as evaluator:
            job=json.loads(evaluator.read('diagnostic-l0-replay.json'))
    output=args.work/'handoff-replay'
    with zipfile.ZipFile(path) as z:
        if not diagnostic:
            job=json.loads(z.read('l0-replay.json'))
        tasks=[dict(x,e37_backend=args.backend) for x in job['tasks'] if not args.id or x['id'] in args.id]
        if not tasks or args.id and set(args.id)!={x['id'] for x in tasks}:
            raise ValueError('Unknown natural replay ID')
        for task in tasks:
            case=task['case_id']
            if not re.fullmatch('[A-Za-z0-9-]+',case):
                raise ValueError('Invalid case path')
            member=f'targets/{case}.rgb'
            data=z.read(member)
            if native.sha(data)!=task['target_hash']:
                raise ValueError('Blind training hash does not match the task')
            record=natural_receipt(manifest,task,diagnostic)
            if not diagnostic and rig_hash(task['rig'])!=record['initial_hash']:
                raise ValueError('Blind physical start differs from handoff receipt')
            put(output/member,data)
    backend=args.backend.removeprefix('L0-')
    suffix=hashlib.sha256(native.payload(tasks)).hexdigest()[:12]
    folder=native.call(args,output,f'{backend}-{suffix}','e36-l0',tasks)
    for task in tasks:
        path=folder/task['id']
        record=natural_receipt(manifest,task,diagnostic)
        sc=native.load(path/'scene.json')
        result=native.load(path/'result.json')
        first=first_native(path)
        if (record['camera_sha256']!=native.sha(native.payload(sc['camera_ids'])) or
                rig_hash(task['rig'])!=result['initial_hash'] or record['target_hash']!=result['target_hash'] or
                record['scene_hash']!=sc['scene_hash'] or (not diagnostic or task['method']=='N3') and
                first['rig_hash']!=record['first_native_lm_evaluation']['rig_hash']):
            raise ValueError(f'Native scene, camera, or actual first pose changed in {path}')
        print(task['id'],args.backend,first['rig_hash'],result['stop'])


def natural_receipt(manifest,task,diagnostic):
    ident=task['id'].rsplit('-',1)[0] if diagnostic else task['id']
    return next(r for r in manifest['natural'] if r['id']==ident)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('package','replay'))
    p.add_argument('--work',type=Path,default=plan.WORK)
    p.add_argument('--report',type=Path,default=plan.REPORT)
    p.add_argument('--project',type=Path,default=native.PROJECT)
    p.add_argument('--unity',type=Path,default=native.LOCAL_UNITY)
    p.add_argument('--spec',type=Path)
    p.add_argument('--pack',type=Path)
    p.add_argument('--diagnostic-pack',type=Path)
    p.add_argument('--backend',choices=plan.MODES,default=plan.MODES[0])
    p.add_argument('--id',action='append')
    return p


if __name__=='__main__':
    args=parser().parse_args()
    (package if args.action=='package' else replay)(args)
