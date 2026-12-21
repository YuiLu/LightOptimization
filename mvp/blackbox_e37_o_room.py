"""Freeze the two additional natural Room U256 pools and Candidate S0 starts.

Only the frozen dictionary and S0 selector run; no continuous LM is started.
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from blackbox_e37_o_preflight import UNITY, WORK, read_bytes, sha, write_frozen
from blackbox_e37_o_support import CASES, pose_hash, published_arc, rig_f32, rows


def freeze(args):
    args.work = args.work.resolve()
    if not args.work.is_relative_to(WORK.resolve()):
        raise ValueError(f'Use directories below {WORK}')
    report = rows((args.work/'preflight-evaluator/repeat-audit.csv').read_bytes())
    if len(report) != 48 or any(r['passed'] != 'True' for r in report):
        raise ValueError('E37 native GT gate is not satisfied')
    args.project = args.work/'preflight-project'
    if not (args.project/'.e37-preflight.json').exists() or (args.project/'Temp/UnityLockfile').exists():
        raise ValueError('Use a warmed, unlocked Candidate preflight project')
    # No online result controls the seed choice or S0 selection.
    tasks = []
    with published_arc('optimizer-blind-handoff.zip')[0] as z:
        lock = next(x for x in json.loads(z.read('l0-replay.json'))['tasks'] if x['id']=='room256-3319-A0')
        case = lock['case_id']
        data = z.read(f'targets/{case}.rgb')
    if sha(data) != lock['target_hash']:
        raise ValueError('Frozen Room target hash mismatch')
    blind = args.work/'new-room-blind'
    read_bytes(blind/'targets'/f'{case}.rgb', data)
    for key, (scene, seed, count, archived) in CASES.items():
        if not archived:
            tasks.append(dict(id=key, case_id=case, scene=scene, scene_hash=lock['scene_hash'], k=7, seed=seed,
                              views=[0], pool_size=count, target_hash=lock['target_hash']))
    write_frozen(blind/'room-plan.json', dict(tasks=tasks, generator='E36Frames/FreeSequence pure U; no pool override',
                                             selector='E36S0Regression/E36FrozenS0', optimization='none'))
    sys.path.insert(0, str(args.work/'candidate-inputs/mvp'))
    import blackbox_e32c as c
    batch = 'E37-room-dictionaries'
    out = c.call(args, blind, batch, 'e36-dictionary', tasks)
    selections, pools = [], {}
    for task in tasks:
        key, n = task['id'], task['pool_size']
        source = out/key/'pool.csv'
        table = rows(source.read_bytes())
        if len(table) != n or [int(r['index']) for r in table] != list(range(n)):
            raise ValueError(f'Invalid natural pool IDs: {key}')
        pools[key] = [dict((ax, float(r[ax])) for ax in 'xyz') for r in table]
        cap = json.loads((out/key/'capture.json').read_bytes())
        if cap['olat_images'] != n or cap['views'] != 1:
            raise ValueError(f'Invalid native dictionary receipt: {key}')
        selections.append(dict(task, pool_override=pools[key], e36_dictionary_batch=batch, e36_dictionary_key=key,
                               selector='S0', generator='G0'))
    selection = c.call(args, blind, 'E37-room-S0', 'e36-s0-regression', selections)
    frozen = {}
    for task in tasks:
        key = task['id']
        source = out/key
        sel = selection/key/'baseline.csv'
        table = rows(sel.read_bytes())
        ids = [int(r['id']) for r in table]
        if len(set(ids)) != 7 or len(ids) != 7 or min(ids) < 0 or max(ids) >= task['pool_size']:
            raise ValueError(f'Invalid S0 selected IDs: {key}')
        rig = [{'p': pools[key][i], 'intensity': float(r['intensity'])} for i,r in zip(ids, table, strict=True)]
        if not ((rig_f32(rig)[:,3] >= .055) & (rig_f32(rig)[:,3] <= 9)).all():
            raise ValueError(f'Illegal S0 intensity: {key}')
        frozen[key] = dict(config=task, pool=pools[key], selected_ids=ids, rig=rig, rig_f32_sha256=pose_hash(rig),
                           source_sha256={p.name:sha(p.read_bytes()) for p in (source/'pool.csv', source/'capture.json',
                                                                             source/'frames.csv', sel)},
                           capture=json.loads((source/'capture.json').read_bytes()))
    write_frozen(blind/'frozen-room-starts.json', frozen)
    print(f'Froze {len(frozen)} new natural pools and actual native S0 outputs', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=WORK)
    p.add_argument('--unity', type=Path, default=UNITY)
    freeze(p.parse_args())
