"""Recover the six historical E38 inputs and audit both assignment conventions."""
import csv
import io
import json
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from blackbox_e38_o_lock import CASES, DOC, ROOT, W, SID, pre, git, sha, rng, write_frozen
from blackbox_e37_o_support import (published_arc, rows, distances, xyz, rig_f32,
    match_bottleneck, joint_count, pose_hash)


def csv_out(name, items):
    target = DOC/name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        raise ValueError(f'No rows for {name}')
    with target.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in items for k in row)),lineterminator='\n')
        w.writeheader()
        w.writerows(items)


def pose(arr):
    return [dict(p=dict(zip('xyz', map(float, line[:3]))), intensity=float(line[3]))
            for line in np.asarray(arr, dtype='<f4')]


def from_scores(row):
    return pose(np.fromstring(row['rig_xyzI'], sep=';').reshape(-1,4))


def mapping(d, ids, squared=False):
    if not squared:
        order = np.argsort(ids)
        idx, _ = match_bottleneck(d[:,order])
        return order[idx]
    # Same minimax cutoff, then C minimizes the sum of squared distances in input order.
    limit = max(match_bottleneck(d)[1])
    return linear_sum_assignment(np.where(d <= limit, d*d, np.inf))[1]


def paired_options(scene, seed, gt):
    base = rig_f32(gt).astype(float)
    gen = rng(SID[scene],seed)
    for i in range(64):
        v = gen.normal(size=(7,3))
        v /= np.linalg.norm(v, axis=1)[:,None]
        yield i, sha(v.astype('<f8').tobytes()), {str(cm):pose(np.column_stack(
            (base[:,:3] + v*(cm/100.), base[:,3]))) for cm in (1,10,5,20,40,60)}


def single_options(scene, gt):
    gen = rng(SID[scene],700)
    for i in range(64):
        v = gen.normal(size=3)
        v /= np.linalg.norm(v)
        out = {}
        for j in range(7):
            for sign in (1,-1):
                arr = rig_f32(gt).astype(float)
                arr[j,:3] += sign*.1*v
                out[f'{j+1}-{"plus" if sign>0 else "minus"}'] = pose(arr)
        yield i, sha(v.astype('<f8').tobytes()), out


def old_centers(z):
    r = zipfile.ZipFile(ROOT/'docs/blackbox-e37-o/p0-r-repair/repair-receipts.zip')
    for s, key, suffix in [('room','room256-3319','A1'), ('complex','complex512-3337','A3')]:
        for arc, ident in ((z,key+'-'+suffix),(r,key+'-A0')):
            path = next(p for p in arc.namelist() if p.endswith('/'+ident+'/result.json')
                        and (arc is z or '/O0/' in p))
            res = json.loads(arc.read(path))
            assert res['final_hash'] == pose_hash(res['final'])
            yield ident, dict(scene=s, rig=res['final'], source=path, hash=res['final_hash'], F=res['final_F'])


def audit():
    manifest = json.loads((W/'optimizer-handoff-manifest.json').read_bytes())
    for name, info in manifest['packs'].items():
        src = W/name
        assert sha(src.read_bytes()) == info['sha256']
        with zipfile.ZipFile(src) as z:
            assert set(z.namelist()) == set(info['members'])
            assert all(sha(z.read(n))==h for n,h in info['members'].items())
    i,_ = pre.load_candidate_inputs(pre.WORK)
    z,_ = published_arc('native-receipts.zip')
    b,_ = published_arc('optimizer-blind-handoff.zip')
    c = zipfile.ZipFile(W/'optimizer-blind-handoff.zip')
    e = zipfile.ZipFile(W/'independent-evaluator.zip')
    old = json.loads((ROOT/'docs/blackbox-e37-o/historical-starts.json').read_bytes())
    cstarts = {t['id']:t for t in map(json.loads,c.read('optimizer-starts.jsonl').splitlines())}
    estarts = {t['id']:t for t in map(json.loads,b.read('optimizer-starts.jsonl').splitlines())}
    d = {t['id']:t for t in json.loads(e.read('diagnostic-l0-replay.json'))['tasks']}
    csv_out('c-regression.csv',[dict(id=key, rig_sha256=pose_hash(t['rig']), role='historical regression only')
                                  for key,t in d.items()])
    assert len(d)==30
    # Strict provenance checks on the supplementary Room G0 stream and S0 selection.
    e33 = next(t for t in map(json.loads,git('show',f'{pre.CANDIDATE}:docs/blackbox-e33-c/initial-rigs.jsonl').splitlines())
               if t['id']=='e33-room-seven-3301-G0')
    assert e33['generator']=='G0' and e33['selector']=='S0'
    assert e33['selected_pool_indices']==cstarts['room-3301']['candidate_position_ids']
    assert e33['initial_hash']==cstarts['room-3301']['initial_hash']
    assert all(p['source']=='uniform' for p in rows(c.read('pools/room-3301.csv')))
    gt = json.loads(e.read('gt.json'))
    all_rigs, inputs, pairs, receipts = {},[],[],{}
    for key,(scene,seed,size,archived) in sorted(CASES.items()):
        short = f'{scene}-{seed}'
        case = i[scene]['case']
        truth = i[scene]['gt']
        assert pose_hash(gt[case])==pose_hash(truth)
        train, *held = i[scene]['targets']
        assert train==c.read(f'targets/{case}.rgb') and b''.join(held)==e.read(f'held/{case}/pixels.rgb')
        assert len({sha(x) for x in (train,*held)})==3
        t = estarts[key+'-A0'] if archived else cstarts[short]
        raw = z.read(f'dictionaries/A-dictionaries/{key}/pool.csv') if archived else c.read(t['pool'])
        pool = rows(raw)
        assert [int(r['index']) for r in pool]==list(range(size))
        a = np.array([[float(r[k]) for k in 'xyz'] for r in pool],dtype='<f4')
        assert len(np.unique(a,axis=0))==size
        ids = np.array(t['candidate_position_ids'])
        s0 = t['rig_native_parameters']
        assert np.array_equal(a[ids],rig_f32(s0)[:,:3]) and len(set(ids))==7
        assert pose_hash(s0)==t['initial_hash']==sha(bytes.fromhex(t['initial_xyzI_f32le_hex']))
        assert t['target_hash']==sha(train) and t['views']==[0] and t['scene_hash']==i[scene]['scene_hash']
        first = t['first_native_lm_evaluation']
        assert sha(bytes.fromhex(first['xyzI_f32le_hex']))==first['rig_hash']
        if archived:
            assert np.array_equal(a,old[key]['pool_native_f32'])
            assert pose_hash(old[key]['N3'])==pose_hash(s0) and ids.tolist()==old[key]['selected_ids']
            assert old[key]['target_sha256']==sha(train)
        overlap = archived and short in cstarts
        if overlap:
            other = cstarts[short]
            assert raw==c.read(other['pool'])
            for k in ('initial_hash','candidate_position_ids','target_hash','scene_hash','scales','camera_matrices'):
                assert other[k]==t[k], (key,k)
            assert first['rig_hash']==other['first_native_lm_evaluation']['rig_hash']
        rigs = dict(N3=s0)
        receipt = dict(scene=scene,seed=seed,k=7,case_id=case,views=[0],method='lm-only',
                       scene_hash=t['scene_hash'],target_hash=t['target_hash'],e36_scales=t['scales'])
        receipts[key] = dict(template=receipt, pre_spent=t['e36_pre_spent'], s0_input=t['initial_hash'],
                             s0_mapped=first['rig_hash'],camera=t['camera_matrices'], source=t.get('source_id', t['id']))
        pre.read_bytes(W/'blind/targets'/f'{case}.rgb',train)
        pre.read_bytes(W/'evaluator/pools'/f'{key}.csv',raw)
        info = dict(case=key,scene=scene,seed=seed,source=receipts[key]['source'],selector='G0/S0',
                    cross_O_C='equal' if overlap else 'one source',pool_size=size,pool_sha256=sha(raw),
                    ordered_positions_sha256=sha(a.tobytes()), selected_ids=';'.join(map(str,ids)),train_sha256=sha(train),
                    camera_sha256=sha(json.dumps(t['camera_matrices'],sort_keys=True).encode()),
                    scale=t['scales'][0], N3_pre_spent_s=t['e36_pre_spent'],N3_input_sha256=pose_hash(s0),
                    N3_historical_first_sha256=first['rig_hash'], historical_first_F=first['F'])
        dist = distances([xyz(l) for l in truth],a)
        for group in ('N2','N4'):
            support = np.arange(size) if group=='N2' else ids
            choices = []
            for rule in (False,True):
                slots = mapping(dist[:,support],support,rule)
                picked = support[slots]
                rig = pose(np.column_stack((a[picked],rig_f32(truth)[:,3])))
                if group=='N4':
                    rig = [rig[j] for j in np.argsort(slots)]
                if rule and short in cstarts:
                    assert pose_hash(rig)==pose_hash(d[short+'-'+group]['rig']), (key,group)
                if not rule:
                    rigs[group] = rig
                    info[group+'_max_cm'] = float(100*dist[np.arange(7),picked].max())
                    if archived:
                        assert pose_hash(rig)==pose_hash(old[key][group])
                choices.append((picked,rig))
            for j in range(7):
                o_id,c_id = (int(x[0][j]) for x in choices)
                oi,ci = (r[1][j]['intensity'] for r in choices)
                pairs.append(dict(case=key,group=group,gt_index=j+1,O_id=o_id,C_id=c_id,
                    O_cm=100*dist[j,o_id],C_cm=100*dist[j,c_id],output_slot=j+1,
                    O_slot_I=oi,C_slot_I=ci,slot_I_delta=oi-ci,rig_equal=pose_hash(choices[0][1])==pose_hash(choices[1][1])))
        info['N3_joint_count']=joint_count(truth,s0)
        inputs.append(info)
        all_rigs[key]=rigs
    assert sum(x['cross_O_C']=='equal' for x in inputs)==3
    write_frozen(W/'evaluator/states.json',dict(old_centers(z)))
    write_frozen(W/'evaluator/historical.json',all_rigs)
    write_frozen(W/'evaluator/receipts.json',receipts)
    csv_out('inputs.csv',inputs)
    csv_out('assignments.csv',pairs)
    print('6 cases, 3 O/C overlaps. Assignment differences:',sum(p['O_id']!=p['C_id'] for p in pairs))
    print('Historical C diagnostics:', len(d), 'unique poses:', len(set(pose_hash(x['rig']) for x in d.values())))
    return i,receipts,all_rigs


if __name__=='__main__':
    audit()
