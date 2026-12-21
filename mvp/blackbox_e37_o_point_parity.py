"""Paired Point solver crossover under the frozen E36-C native host.

This isolates the two Runtime builds. It is not a test of the legacy E36-O
scene adapter or Spot C3-A and never authorizes aliasing those paths.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np

from blackbox_e37_o_preflight import CANDIDATE, L0, ROOT, U0, UNITY, WORK, git, read_bytes, sha, write_frozen
from blackbox_e37_o_support import rows, pose_hash, published_arc

RUNTIME = 'Light/Assets/LightingMvp/Runtime/'
ADAPTER = 'Light/Assets/LightingMvp/Editor/E32CandidateLm.cs'
SOLVER = RUNTIME + 'ImageJacobianLmTrustRegion.cs'
EXTRA = RUNTIME + 'E33ActiveSet.cs'
POINT_PASS = ('room-near2-1109-C1', 'complex-free2-1109-C1')
POINT_FAIL = ('room256-3319-A0', 'complex512-3337-A0')
RTOL, ATOL = 1e-6, 1e-10


def insert_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f'Expected unique pinned instrumentation anchor: {anchor}')
    return code.replace(anchor, replacement)


def instrumentation(data):
    code = data.decode('utf-8').replace('\r\n', '\n')
    code = insert_once(code, 'internal Lamp[] Best;', '''internal Lamp[] Best;
                internal string FirstModel;
                internal string FirstColumns;
                internal string FirstFrame;
                internal string FirstCenter;
                internal string FirstCenterF;
                internal readonly System.Collections.Generic.List<string> Trials = new();''')
    code = insert_once(code, '                Save(dir, "result.json", new ArmReceipt', '''                File.WriteAllText(Path.Combine(dir, "first-model.csv"), arm.FirstModel ?? "");
                File.WriteAllText(Path.Combine(dir, "first-columns.csv"), arm.FirstColumns ?? "");
                File.WriteAllText(Path.Combine(dir, "first-center.csv"), (arm.FirstCenter ?? "") + "\\n" + (arm.FirstFrame ?? "") + "\\n" + (arm.FirstCenterF ?? "") + "\\n");
                File.WriteAllLines(Path.Combine(dir, "trust-trials.csv"), new[] {"iteration,query,source,status,legal,accepted,prediction,actual,rho,F,best_F,shrinks,constraint,theta,unclipped_step,radius_step,actual_step,damping,position_radius,intensity_radius"}.Concat(arm.Trials));
                Save(dir, "result.json", new ArmReceipt''')
    code = insert_once(code, '                var settings = new Lm.TrustSettings {', '''                string Vector(double[] v) => v == null ? "" : string.Join(";", v.Select(Num));
                string Physical(Lamp[] rig) => string.Join(";", rig.SelectMany(l => new double[] { l.p.x, l.p.y, l.p.z, l.intensity }).Select(Num));
                var settings = new Lm.TrustSettings {
                    AuditColumns = (_, columns) => {
                        if (arm.FirstColumns != null) return;
                        var bytes = new byte[frame.Length * sizeof(float)];
                        arm.FirstColumns = string.Join("\\n", columns.Select(col => {
                            Buffer.BlockCopy(col, 0, bytes, 0, bytes.Length);
                            return Sha(bytes);
                        })) + "\\n";
                    },
                    Jacobian = j => {
                        if (arm.FirstModel != null) return;
                        arm.FirstModel = string.Join("\\n", Vector(j.Gram.Cast<double>().ToArray()), Vector(j.Gradient),
                            Vector(j.Theta), Vector(j.PhysicalSteps), string.Join(";", j.Stencils), Num(j.Blocked), Num(j.Query)) + "\\n";
                    },
                    Trial = t => arm.Trials.Add(Fields(t.Iteration, t.Query, t.Source, t.Status, t.Legal ? 1 : 0,
                        t.Accepted ? 1 : 0, Num(t.Predicted), Num(t.Actual), Num(t.Ratio), Num(t.CurrentLoss), Num(t.BestLoss),
                        t.Shrinks, t.Constraint, Vector(t.Theta), Vector(t.UnclippedStep), Vector(t.RadiusLimitedStep), Vector(t.Step),
                        Vector(t.Damping), Vector(t.PositionRadius), Vector(t.IntensityRadius))),''')
    code = insert_once(code, '                    arm.Record("lm_" + phase, rig, f);', '''                    if (phase == "initial" && arm.FirstCenter == null)
                    {
                        arm.FirstCenter = Physical(rig);
                        arm.FirstFrame = Sha(Pack(frame));
                        arm.FirstCenterF = Num(f);
                    }
                    arm.Record("lm_" + phase, rig, f);''')
    return code.encode('utf-8')


def inputs(work, od):
    arc, _ = published_arc('optimizer-blind-handoff.zip')
    e32 = 'docs/blackbox-e32-c'
    bundle = git('show', f'{CANDIDATE}:{e32}/frozen-inputs.zip')
    expected = json.loads(git('show', f'{CANDIDATE}:{e32}/manifest.json'))['archives']['frozen-inputs.zip']['sha256']
    if sha(bundle) != expected:
        raise ValueError('E32-C frozen archive digest mismatch')
    historical = {row['id']:row for row in rows(git('show', f'{CANDIDATE}:{e32}/trials.csv'))}
    catalog = {row['id']:row for row in map(json.loads, git('show', f'{CANDIDATE}:{e32}/initial-rigs.jsonl').splitlines())}
    locked = {'room': '5d5e11a6f37bba47cefe7e907c488856db74fc63ea5c6a54668a52d93f46b084',
              'complex':'f0857934e241d49d5597cd5bdb1b38b96de2fbfdb13928af764a480f7a7e8501'}
    tasks, recorded = [], {}
    with arc, zipfile.ZipFile(io.BytesIO(bundle)) as e32_frames:
        replay = {x['id']: x for x in json.loads(arc.read('l0-replay.json'))['tasks']}
        for ident in (*POINT_PASS, *POINT_FAIL):
            if ident in POINT_PASS:
                row, init = historical[ident], catalog[ident]
                if row['final_pass'] != '1' or init['camera_ids'] != [0]:
                    raise ValueError(f'Expected historical E32 Point success: {ident}')
                scene, case = row['scene'], row['case_id']
                data = (od / f'{case}.rgb').read_bytes() if od else e32_frames.read(f'evaluator/core-train/{case}/pixels.rgb')
                task = dict(id=ident, case_id=case, scene=scene, scene_hash=locked[scene], target_hash=row['target_hash'],
                            views=[0], k=int(row['k']), rig=init['rig_native_parameters'], seed=int(row['seed']),
                            e36_scales=[float(row['log_p90'])])
                if pose_hash(task['rig']) != row['initial_hash']:
                    raise ValueError(f'E32 published initial native hash changed: {ident}')
                recorded[ident] = dict(classification='historical physical pass', initial_f=float(row['initial_F']),
                                       initial_hash=row['initial_hash'], historical_stop=row['stop'])
            else:
                task = dict(replay[ident])
                data = arc.read(f"targets/{task['case_id']}.rgb")
                recorded[ident] = dict(classification='historical physical fail', initial_hash=pose_hash(task['rig']))
            if sha(data) != task['target_hash']:
                raise ValueError(f"Frozen target does not match: {task['id']}")
            task.update(method='lm-only', e36_pre_spent=0., e36_lm_limit=0.)
            read_bytes(work / 'targets' / f"{task['case_id']}.rgb", data)
            tasks.append(task)
    return tasks, recorded


def compare_results(left, right, tasks, history):
    def same(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return bool(np.isfinite(x).all() and np.isfinite(y).all() and x.shape == y.shape and
                    (np.abs(x-y) <= ATOL + RTOL*np.maximum(np.abs(x), np.abs(y))).all())

    def fvec(s):
        return np.array([float(x) for x in s.split(';')], dtype=np.float64)

    checks = []
    for task in tasks:
        ident = task['id']
        a, b = left / ident, right / ident
        pa, pb = [json.loads((p/'result.json').read_bytes()) for p in (a, b)]
        ca, cb = [(p/'first-center.csv').read_text().splitlines() for p in (a, b)]
        ma, mb = [(p/'first-model.csv').read_text().splitlines() for p in (a, b)]
        ta, tb = [rows((p/'trust-trials.csv').read_bytes()) for p in (a, b)]
        exact_cols = (a/'first-columns.csv').read_bytes() == (b/'first-columns.csv').read_bytes() != b''
        records = [t for t in ta if t['accepted'] == '1'], [t for t in tb if t['accepted'] == '1']
        status = ('stop', 'models', 'accepted', 'rejected', 'lm_cameras', 'total_cameras')
        same_timing_budget = all(0 < p['lm_time'] <= 300 for p in (pa, pb))
        initial_hash_match = pa['initial_hash'] == pb['initial_hash'] == history[ident]['initial_hash']
        finite_comp = {}
        if min(len(ca), len(cb)) >= 3:
            finite_comp = dict(first_center_match=np.array_equal(fvec(ca[0]).astype('<f4'), fvec(cb[0]).astype('<f4')),
                               first_frame_match=ca[1] == cb[1], first_F_match=same(float(ca[2]), float(cb[2])),
                               first_F_O0=ca[2], first_F_O1=cb[2])
        if min(len(ma), len(mb)) >= 7:
            finite_comp.update(gram=same(fvec(ma[0]), fvec(mb[0])), gradient=same(fvec(ma[1]), fvec(mb[1])),
                               gram_max_abs=float(np.max(abs(fvec(ma[0])-fvec(mb[0])))),
                               gradient_max_abs=float(np.max(abs(fvec(ma[1])-fvec(mb[1])))),
                               stencil_steps_match=ma[3:] == mb[3:])
        proposals_equivalent = len(records[0]) == len(records[1]) and all(
            x['query'] == y['query'] and same(fvec(x['theta']), fvec(y['theta'])) and
            all(same(float(x[k]), float(y[k])) for k in ('prediction', 'actual', 'rho', 'F'))
            for x, y in zip(*records, strict=True))
        flags = dict(target_match=pa['target_hash'] == pb['target_hash'] == task['target_hash'],
                     rig_match=initial_hash_match, initial_F_match=same(pa['initial_F'], pb['initial_F']),
                     first_center_match=finite_comp.get('first_center_match', False),
                     first_frame_match=finite_comp.get('first_frame_match', False),
                     first_F_match=finite_comp.get('first_F_match', False), exact_j_columns=exact_cols,
                     numeric_gram=finite_comp.get('gram', False), numeric_gradient=finite_comp.get('gradient', False),
                     stencil_steps_match=finite_comp.get('stencil_steps_match', False), proposals_match=proposals_equivalent,
                     final_hash_match=pa['final_hash'] == pb['final_hash'], final_F_match=same(pa['final_F'], pb['final_F']),
                     stop_count_match=all(pa[k] == pb[k] for k in status), same_300_s_budget=same_timing_budget)
        status = 'completed_pass' if all(flags.values()) else 'completed_fail'
        checks.append(dict(case=ident, reference=history[ident]['classification'], status=status, **flags,
                           first_F_O0=finite_comp.get('first_F_O0'), first_F_O1=finite_comp.get('first_F_O1'),
                           gram_max_abs=finite_comp.get('gram_max_abs'), gradient_max_abs=finite_comp.get('gradient_max_abs'),
                           final_F_O0=pa['final_F'], final_F_O1=pb['final_F'], stop_O0=pa['stop'], stop_O1=pb['stop'],
                           seconds_O0=pa['lm_time'], seconds_O1=pb['lm_time'], images_O0=pa['lm_cameras'], images_O1=pb['lm_cameras']))
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=WORK)
    p.add_argument('--unity', type=Path, default=UNITY)
    p.add_argument('--historical-targets', type=Path, help='Optional local byte-for-byte copy of the published E32-C targets')
    p.add_argument('--o0-control', action='store_true', help='Repeat only the identical O0 build in a fresh process')
    args = p.parse_args()
    base = args.work.resolve()
    if not base.is_relative_to(WORK.resolve()):
        raise ValueError(f'Use directories below {WORK}')
    # This is the warmed disposable project from the successful native GT preflight.
    preflight_status = rows((base/'preflight-evaluator/repeat-audit.csv').read_bytes())
    if len(preflight_status) != 48 or any(row['passed'] != 'True' for row in preflight_status):
        raise ValueError('Native GT repeat gate has not passed')
    project = base/'preflight-project'
    if not (project/'.e37-preflight.json').exists() or (project/'Temp/UnityLockfile').exists():
        raise ValueError('No unlocked disposable E37 editor project')
    folder = base/'point-parity-blind'
    tasks, history = inputs(folder, args.historical_targets)
    candidate_solver, frozen_solver, u0_solver, u0_active = [git('show', f'{rev}:{path}') for rev, path in
        [(CANDIDATE,SOLVER), (L0,SOLVER), (U0,SOLVER), (U0,EXTRA)]]
    if candidate_solver != frozen_solver:
        raise ValueError('O0 Candidate solver is not the frozen L0 blob')
    adapter = git('show', f'{CANDIDATE}:{ADAPTER}')
    patched = instrumentation(adapter)
    # Refuse to silently omit other changed runtime files.
    changed = git('diff','--name-only',L0,U0,'--',RUNTIME).decode().splitlines()
    if sorted(changed) != sorted([SOLVER, EXTRA]):
        raise ValueError(f'Unexpected Runtime delta: {changed}')
    write_frozen(folder/'protocol.json', dict(stage='P0-R Point Runtime crossover', l0=L0, u0=U0, host=CANDIDATE,
        source={'O0':sha(frozen_solver), 'O1':sha(u0_solver), 'active_set_disabled_source':sha(u0_active),
                'candidate_uninstrumented_host':sha(adapter), 'candidate_instrumented_host':sha(patched)},
        rtol=RTOL, atol=ATOL, budget_s=300, fallback='None', numerical_rule='abs(a-b)<=atol+rtol*max(abs(a),abs(b))',
        exact=['target', 'native start', 'first normalized float32 rig', 'first RGB', 'J column hashes',
               'FD step and stencil sequence', 'final native rig', 'stop and count'],
        tasks=tasks, history=history, scope_exclusion='E36-O historical E27/E31 editor adapter and Spot C3-A not exercised'))
    changed_paths = {r:project / r.removeprefix('Light/') for r in (ADAPTER, SOLVER, EXTRA)}
    originals = {k: changed_paths[k].read_bytes() for k in (ADAPTER, SOLVER)}
    normalized = lambda x: x.replace(b'\r\n', b'\n')
    if any(normalized(originals[k]) != normalized(want) for k, want in [(ADAPTER, adapter), (SOLVER, frozen_solver)]) or changed_paths[EXTRA].exists():
        raise ValueError('Disposable Candidate project has different sources (excluding line endings)')
    sys.path.insert(0, str(base/'candidate-inputs/mvp'))
    import blackbox_e32c as c
    runs = ('O0-control',) if args.o0_control else ('O0','O1')
    out = {'O0': folder/'point-parity-O0'} if args.o0_control else {}
    try:
        changed_paths[ADAPTER].write_bytes(patched)
        changed_paths[SOLVER].write_bytes(frozen_solver)
        for backend in runs:
            tag = f'point-parity-{backend}'
            binary_path = folder/f'binary-{backend}.json'
            if binary_path.is_file() and all((folder/tag/t['id']/'complete').is_file() for t in tasks):
                out[backend] = folder/tag
                continue
            if backend == 'O1':
                changed_paths[SOLVER].write_bytes(u0_solver)
                changed_paths[EXTRA].write_bytes(u0_active)
            out[backend] = c.call(SimpleNamespace(project=project, unity=args.unity), folder,
                                  f'point-parity-{backend}', 'e36-l0', tasks)
            binary = {d.name:sha(d.read_bytes()) for d in sorted((project/'Library/ScriptAssemblies').glob('Assembly-CSharp*.dll'))}
            write_frozen(folder/f'binary-{backend}.json', binary)
    finally:
        changed_paths[ADAPTER].write_bytes(originals[ADAPTER])
        changed_paths[SOLVER].write_bytes(originals[SOLVER])
        for ext in (changed_paths[EXTRA], changed_paths[EXTRA].with_suffix('.cs.meta')):
            if ext.is_file():
                if not ext.resolve().is_relative_to(project.resolve()):
                    raise ValueError(f'Invalid staged source filepath: {ext}')
                ext.unlink()
    second = 'O0-control' if args.o0_control else 'O1'
    tab = compare_results(out['O0'], out[second], tasks, history)
    if args.o0_control:
        tab = [{k.replace('_O1', '_O0_repeat'):v for k,v in row.items()} for row in tab]
    with (folder/('same-backend-parity.csv' if args.o0_control else 'baseline-parity.csv')).open('w', newline='', encoding='utf-8') as f:
        ledger = csv.DictWriter(f, fieldnames=list(tab[0]))
        ledger.writeheader()
        ledger.writerows(tab)
    for row in tab:
        print(row['case'], row['status'], row['stop_O0'], row.get('stop_O1', row.get('stop_O0_repeat')), flush=True)
    if any(row['status'] != 'completed_pass' for row in tab):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
