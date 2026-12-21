"""Fixed first-model trace for the two frozen E37 P0-R Candidate failures.

No new optimization arms: stop at the first model before a proposal. Observe
attachments on only the explicitly tagged tasks, keeping raw-only controls
in the same DLL. No modifications to the production project or solver.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from blackbox_e37_o_point_parity import ADAPTER, EXTRA, POINT_FAIL, RTOL, ATOL, SOLVER, insert_once, instrumentation
from blackbox_e37_o_preflight import CANDIDATE, L0, UNITY, WORK, git, read_bytes, sha, write_frozen
from blackbox_e37_o_support import rows

OBS = 'Light/Assets/LightingMvp/Editor/NativeExperimentRendering.cs'


def patch_adapter(adapter):
    code = instrumentation(adapter).decode('utf-8')
    code = insert_once(code, 'private readonly StreamWriter draws, scores;', '''private readonly StreamWriter draws, scores;
                private readonly ShadowAtlasObserver e37Atlas;
                private readonly string e37Dir;
                private readonly System.Collections.Generic.List<(string info, byte[] rgb)> e37Frames = new();
                internal bool E37Collect = true;
                internal void WriteE37Trace()
                {
                    File.WriteAllLines(Path.Combine(e37Dir, "frames.csv"),
                        new[] { "index,stage,shadow,rig_xyzI,rgb_sha256,atlas" }.Concat(e37Frames.Select(x => x.info)));
                    using var file = File.Create(Path.Combine(e37Dir, "frames.rgb"));
                    foreach (var x in e37Frames) file.Write(x.rgb, 0, x.rgb.Length);
                    e37Frames.Clear();
                }''')
    code = insert_once(code, 'Scene = scene; Task = task; Watch = watch;', '''Scene = scene; Task = task; Watch = watch;
                    e37Dir = dir;
                    if (task.method == "e37-atlas-audit") e37Atlas = new ShadowAtlasObserver(scene.Lights);''')
    code = insert_once(code, 'rgb = Scene.Capture(rig, shadows, rgb, indices: views);', '''var flags = E37Collect && e37Atlas != null ? new string[n] : null;
                    rgb = Scene.Capture(rig, shadows, rgb, atlas: flags != null ? e37Atlas : null, signatures: flags, indices: views);
                    if (E37Collect)
                    {
                        var bytes = Pack(rgb);
                        var pose = string.Join(";", rig.SelectMany(l => new[] { l.p.x, l.p.y, l.p.z, l.intensity }).Select(x => Num(x)));
                        e37Frames.Add((Fields(e37Frames.Count, stage, shadows, pose, Sha(bytes), flags == null ? "" : string.Join("/", flags)), bytes));
                    }''')
    code = insert_once(code, 'draws.Dispose(); scores.Dispose();', 'draws.Dispose(); scores.Dispose(); e37Atlas?.Dispose();')
    code = insert_once(code, 'AuditColumns = (_, columns) => {', '''FinishAfterModel = _ => { arm.E37Collect = false; return true; },
                    AuditColumns = (_, columns) => {''')
    code = insert_once(code, '                File.WriteAllText(Path.Combine(dir, "first-model.csv")', '''                arm.WriteE37Trace();
                File.WriteAllText(Path.Combine(dir, "first-model.csv")''')
    return code.encode('utf-8')


def patch_observer(source):
    code = source.decode('utf-8').replace('\r\n', '\n')
    return insert_once(code, 'signature = $"{atlas?.rt?.width ?? 0}', '''var order = Enumerable.Range(0, visible.Length).Select(i => Array.IndexOf(lamps, visible[i].light) + 1);
                signature = $"{string.Join(";", order)}|{atlas?.rt?.width ?? 0}''').encode('utf-8')


def launch(unity, project, folder, tag, tasks, workers, role='e36-l0'):
    job = folder / f'{tag}.json'
    write_frozen(job, dict(role=role, tasks=tasks))
    out = folder / tag
    logs = sorted(folder.glob(f'unity-{tag}-*.log'))
    if not all((out/t['id']/'complete').is_file() for t in tasks):
        log = folder / f'unity-{tag}-{len(logs) + 1:02d}.log'
        print(f'{tag}: {len(tasks)} tasks, {workers} workers; {log}', flush=True)
        start = time.perf_counter()
        subprocess.run([str(unity), '-batchmode', '-force-d3d11', '-job-worker-count', str(workers),
                        '-projectPath', str(project), '-executeMethod',
                        'LightingMvp.Editor.NativeRecoveryExperiment.BatchE32Candidate',
                        '-e32Job', str(job), '-logFile', str(log)], check=True,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        binary = {d.name: sha(d.read_bytes()) for d in sorted((project/'Library/ScriptAssemblies').glob('Assembly-CSharp*.dll'))}
        write_frozen(folder / f'binary-{tag}.json', dict(assemblies=binary, wall_seconds=time.perf_counter()-start, log=log.name))
    if not all((out/t['id']/'complete').is_file() for t in tasks):
        raise ValueError(f'Missing native completion marker: {out}')
    return out


def vector(line):
    return np.array([float(x) for x in line.split(';')])


def model_delta(a, b):
    aa, bb = vector(a), vector(b)
    if aa.shape != bb.shape or not np.isfinite(aa).all() or not np.isfinite(bb).all():
        raise ValueError('Bad model vectors')
    error = np.abs(aa-bb)
    misses = error > ATOL + RTOL*np.maximum(np.abs(aa), np.abs(bb))
    return float(np.max(error)), int(np.count_nonzero(misses))


def trace_delta(a, b, target, scale):
    """Same native raw sequence/states; independent measure using frozen scale."""
    la, lb = [rows((p/'frames.csv').read_bytes()) for p in (a, b)]
    size = len(target)
    t = np.frombuffer(target, dtype='<f4').astype('float64')
    lt = np.copysign(np.log1p(np.abs(t)/scale), t)
    norm = np.linalg.norm(lt)**2 + 1e-12
    result = []
    if not (len(la) == len(lb) and len(la) > 10):
        raise ValueError('Raw traces must cover the same full first-model sequence')
    with (a/'frames.rgb').open('rb') as af, (b/'frames.rgb').open('rb') as bf:
        for x, y in zip(la, lb, strict=True):
            if any(x[k] != y[k] for k in ('index','stage','shadow','rig_xyzI')):
                raise ValueError(f'Unequal initial query sequence: {x} / {y}')
            raw_a, raw_b = af.read(size), bf.read(size)
            if sha(raw_a) != x['rgb_sha256'] or sha(raw_b) != y['rgb_sha256']:
                raise ValueError('Damaged trace')
            xa, xb = [np.frombuffer(raw, dtype='<f4').astype('float64') for raw in (raw_a, raw_b)]
            diff = np.abs(xa-xb)
            ra, rb = [np.copysign(np.log1p(np.abs(v)/scale), v)-lt for v in (xa, xb)]
            order_a, _, layout_a = x['atlas'].partition('|')
            order_b, _, layout_b = y['atlas'].partition('|')
            result.append(dict(index=x['index'], stage=x['stage'], shadow=x['shadow'],
                               raw_exact=raw_a == raw_b,
                               raw_relative_l2=np.linalg.norm(diff)/max(np.linalg.norm(xa), 1e-12),
                               log_F_delta=abs(np.sum((ra-rb)*(ra+rb)))/norm,
                               rgb_max_abs=np.max(diff), changed_channels=np.count_nonzero(diff),
                               atlas_observed=bool(x['atlas'] and y['atlas']), order_A=order_a, order_B=order_b,
                               layout_equal=layout_a == layout_b, layout_A=layout_a, layout_B=layout_b,
                               rgb_A=x['rgb_sha256'], rgb_B=y['rgb_sha256']))
        if af.read(1) or bf.read(1):
            raise ValueError('Unexpected extra frame bytes')
    return result


def csv_out(path, data):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def analyze(folder, workers, base_tasks):
    summary, records = [], []
    for task in base_tasks:
        ident = task['id']
        p, q = (folder/f'audit-w{workers}-{i}' for i in (1, 2))
        for tag, a, b in [('cross-raw',p/f'{ident}-raw1',q/f'{ident}-raw1'),
                          ('cross-atlas',p/f'{ident}-atlas1',q/f'{ident}-atlas1'),
                          ('same-raw-p1',p/f'{ident}-raw1',p/f'{ident}-raw2'),
                          ('same-raw-p2',q/f'{ident}-raw1',q/f'{ident}-raw2'),
                          ('same-atlas-p1',p/f'{ident}-atlas1',p/f'{ident}-atlas2'),
                          ('same-atlas-p2',q/f'{ident}-atlas1',q/f'{ident}-atlas2'),
                          ('observer-p1',p/f'{ident}-raw1',p/f'{ident}-atlas1')]:
            target = (folder/'targets'/f"{task['case_id']}.rgb").read_bytes()
            values = trace_delta(a, b, target, task['e36_scales'][0])
            records.extend(dict(case=ident, comparison=tag, **r) for r in values)
            ma, mb = [(z/'first-model.csv').read_text().splitlines() for z in (a,b)]
            j1, j2 = [(z/'first-columns.csv').read_text().splitlines() for z in (a,b)]
            if not (ma[2:5] == mb[2:5] and len(j1) == len(j2) == 4*task['k']):
                raise ValueError('First model center/layout changed')
            gram, gram_out = model_delta(ma[0], mb[0])
            gradient, gradient_out = model_delta(ma[1], mb[1])
            summary.append(dict(case=ident, comparison=tag, workers=workers, count=len(values),
                                exact_frames=sum(r['raw_exact'] for r in values),
                                repeat_gate_pass=sum(r['raw_relative_l2'] <= 1e-5 and r['log_F_delta'] <= 1e-10 for r in values),
                                changed_hard=sum(not r['raw_exact'] and r['shadow']=='Hard' for r in values),
                                changed_off=sum(not r['raw_exact'] and r['shadow']=='None' for r in values),
                                changed_order=sum(r['atlas_observed'] and r['order_A'] != r['order_B'] for r in values),
                                changed_layout=sum(r['atlas_observed'] and not r['layout_equal'] for r in values),
                                raw_max=max(r['raw_relative_l2'] for r in values), log_F_max=max(r['log_F_delta'] for r in values),
                                exact_columns=sum(i == j for i,j in zip(j1,j2,strict=True)), cols=len(j1),
                                gram_max_abs=gram, gram_outside=gram_out, gradient_max_abs=gradient, gradient_outside=gradient_out))
    csv_out(folder / f'frames-w{workers}.csv', records)
    csv_out(folder / f'summary-w{workers}.csv', summary)
    print('\n'.join(str(r) for r in summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, choices=(0,1,4), required=True)
    p.add_argument('--unity', type=Path, default=UNITY)
    a = p.parse_args()
    project = WORK/'preflight-project'
    if not (project/'.e37-preflight.json').is_file() or (project/'Temp/UnityLockfile').exists():
        raise ValueError('Requires the unlocked disposable E37 Candidate project')
    folder = WORK/'p0r-first-model'
    orig = WORK/'point-parity-blind'
    tasks = [t for t in json.loads((orig/'protocol.json').read_bytes())['tasks'] if t['id'] in POINT_FAIL]
    if len(tasks) != 2 or any(t['views'] != [0] or len(t['e36_scales']) != 1 for t in tasks):
        raise ValueError('Trace is single-view and uses exactly the two frozen failure starts')
    for t in tasks:
        file = Path(t['case_id'] + '.rgb')
        blob = (orig/'targets'/file).read_bytes()
        if sha(blob) != t['target_hash']:
            raise ValueError('Changed target')
        read_bytes(folder/'targets'/file, blob)
    patched, original = {}, {}
    for rel, change in ((ADAPTER, patch_adapter),(OBS, patch_observer)):
        pinned = git('show', f'{CANDIDATE}:{rel}')
        path = project/rel.removeprefix('Light/')
        original[path] = path.read_bytes()
        if original[path].replace(b'\r\n',b'\n') != pinned.replace(b'\r\n',b'\n'):
            raise ValueError(f'Non-frozen source: {path}')
        patched[path] = change(pinned)
    solver = git('show', f'{L0}:{SOLVER}')
    if (project/SOLVER.removeprefix('Light/')).read_bytes().replace(b'\r\n',b'\n') != solver.replace(b'\r\n',b'\n') or (project/EXTRA.removeprefix('Light/')).exists():
        raise ValueError('Expected unmodified L0 Runtime')
    plan = [dict(t, id=f"{t['id']}-{mode}{rep}", method='e37-atlas-audit' if mode=='atlas' else 'lm-only')
            for t in tasks for mode in ('raw','atlas') for rep in (1,2)]
    write_frozen(folder/'protocol.json', dict(stage='P0-R: fixed first-model diagnostic, not an online comparison',
                terms=dict(workers=[4,1,0], numeric_atol=ATOL, numeric_rtol=RTOL, budget_s=300,
                           per_worker_configuration_processes=2), tasks=plan, solver_sha256=sha(solver),
                source_sha256={path.name:sha(value) for path,value in patched.items()}))
    try:
        for path, value in patched.items():
            path.write_bytes(value)
        for rep in (1,2):
            launch(a.unity, project, folder, f'audit-w{a.workers}-{rep}', plan, a.workers)
    finally:
        for path, value in original.items():
            path.write_bytes(value)
    analyze(folder, a.workers, tasks)


if __name__ == '__main__':
    main()
