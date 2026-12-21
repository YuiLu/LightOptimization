"""P0-R Spot/C3-A Runtime crossover on two published E32-O success controls.

Runs the historical E27 -> E31Refine -> RunLm C3-A adapter in a disposable
copy, changing only the Runtime. Does not alias the E36-O outer adapter.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

import numpy as np

from blackbox_e29_report import decode_target
from blackbox_e35_o_report import physical_matching
from blackbox_e37_o_first_model import csv_out, model_delta
from blackbox_e37_o_point_parity import ATOL, RTOL, EXTRA, SOLVER, insert_once
from blackbox_e37_o_preflight import L0, ROOT, U0, UNITY, WORK, git, read_bytes, sha, write_frozen
from blackbox_e37_o_support import rows

CASES = ('OR-double-spot-color-live', 'OR-room-color-48D-live')
EDITOR = 'Assets/LightingMvp/Editor/'
DOC = ROOT/'docs/blackbox-e32-o'


def patched_search(source):
    text = source.decode('utf-8').replace('\r\n', '\n')
    text = insert_once(text, '                    float[][] borrowed = null;', '''                    byte[] E37Pack(float[] values)
                    {
                        var data = new byte[values.Length * sizeof(float)];
                        Buffer.BlockCopy(values, 0, data, 0, data.Length);
                        return data;
                    }
                    string E37Sha(byte[] data)
                    {
                        using var hash = System.Security.Cryptography.SHA256.Create();
                        return BitConverter.ToString(hash.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
                    }
                    bool e37ModelWritten = false;
                    float[][] borrowed = null;
                    if (!modelOnly && label == "main") settings.AuditColumns = (_, cols) => {
                        if (!e37ModelWritten) File.WriteAllLines(Path.Combine(dir, "e37-columns.txt"), cols.Select(col => E37Sha(E37Pack(col))));
                    };''')
    text = insert_once(text, '                        response?.Finished();', '''                        if (!modelOnly && label == "main" && !e37ModelWritten)
                        {
                            File.WriteAllLines(Path.Combine(dir, "e37-model.txt"), new[] {
                                T(j.Gram.Cast<double>().ToArray()), T(j.Gradient), T(j.Theta), T(j.PhysicalSteps),
                                string.Join(";", j.Stencils), F(j.Blocked), F(j.Query)
                            });
                            e37ModelWritten = true;
                        }
                        response?.Finished();''')
    text = insert_once(text, '                            double f = obj.Evaluate(frame, y);', '''                            double f = obj.Evaluate(frame, y);
                            if (!modelOnly && label == "main" && phase == "initial")
                            {
                                var raw = E37Pack(frame);
                                File.WriteAllBytes(Path.Combine(dir, "e37-center.rgb"), raw);
                                var physical = h.lights.SelectMany(l => new double[] {
                                    (int)l.type, l.enabled ? 1 : 0, (int)l.shadows,
                                    l.transform.position.x, l.transform.position.y, l.transform.position.z,
                                    l.transform.forward.x, l.transform.forward.y, l.transform.forward.z,
                                    l.intensity, l.color.r, l.color.g, l.color.b, l.innerSpotAngle, l.spotAngle, l.range
                                }).ToArray();
                                File.WriteAllLines(Path.Combine(dir, "e37-center.txt"), new[] {
                                    T(physical), E37Sha(raw), F(f), F(obj.scale)
                                });
                            }''')
    return text.encode('utf-8')


def patched_input(source):
    text = source.decode('utf-8').replace('\r\n', '\n')
    text = insert_once(text, '                    for (int i = 0; i < TrainingViews.Length; ++i)', '''                    using var logs = Open("e37-gt-log.csv", "arm,view,frozen_F,repeat_F");
                    for (int i = 0; i < TrainingViews.Length; ++i)''')
    text = insert_once(text, '                        views.WriteLine(string.Join(",", arm.id, v, F(E32Scale)', '''                        var obj = new E23FrameObjective(new[] { f }, Mapping.SignedLog, E32Scale);
                        float[] Linear(NativeRenderBackend.Frame im)
                        {
                            var output = new float[im.PixelCount * 3];
                            for (int j = 0, k = 0; j < im.PixelCount; ++j)
                            {
                                var px = im.Pixel(j); output[k++] = px.r; output[k++] = px.g; output[k++] = px.b;
                            }
                            return output;
                        }
                        var first = Linear(a); var second = Linear(b);
                        void WriteRaw(string tag, float[] rgb)
                        {
                            var bytes = new byte[rgb.Length * sizeof(float)];
                            Buffer.BlockCopy(rgb, 0, bytes, 0, bytes.Length);
                            File.WriteAllBytes(Path.Combine(dir, $"e37-gt-{v}-{tag}.rgb"), bytes);
                        }
                        WriteRaw("first", first); WriteRaw("second", second);
                        logs.WriteLine(string.Join(",", arm.id, v, F(obj.Evaluate(first)), F(obj.Evaluate(second))));
                        views.WriteLine(string.Join(",", arm.id, v, F(E32Scale)''')
    return text.encode('utf-8')


def install_inputs(folder, manifest, full_targets):
    batch = manifest['batches']['realized-O-R-match']
    cases = {name:batch['cases'][name] for name in CASES}
    arms = [a for a in batch['arms'] if a['id'] in CASES]
    archive = 'training-targets-01.zip'
    payload = (DOC/archive).read_bytes()
    if sha(payload) != manifest['new_training_archives'][archive]['sha256']:
        raise ValueError('Published Spot target archive drift')
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for c in cases.values():
            stem = 'targets/' + c['e28Target']
            meta = z.read(stem + '.json')
            train = decode_target(z.read(stem + '.rgb.xor32shuffle'))
            frame = (full_targets / (c['e28Target'] + '.rgb')).read_bytes()
            m = json.loads(meta)
            if (m['id'] != c['e28Target'] or m['hash'] != c['target_sha256']
                    or sha(train) != m['hash'] or sha(frame) != m['framesSha256']
                    or m['framesSha256'] != c['frames_sha256']):
                raise ValueError('Invalid published E32 Spot target')
            read_bytes(folder/(stem+'.rgb'), frame)
            read_bytes(folder/(stem+'.json'), meta)
    return cases, arms, manifest['source'][batch['code']]


def project_copy(seed, path, source):
    if path.exists() and not (path/'.e37-spot.json').is_file():
        raise ValueError('Refusing unmarked experimental project')
    if (seed/'Temp/UnityLockfile').exists() or (path/'Temp/UnityLockfile').exists():
        raise ValueError('Experimental editor project is locked')
    for rel, digest in (source['source'] | {k:source['source'].get(k, v) for k,v in source.get('supplemented_assets', {}).items()}).items():
        if sha((seed/rel).read_bytes()) != digest:
            raise ValueError(f'Unverified E32 final project source: {rel}')
    groups = ('Assets', 'Packages', 'ProjectSettings', 'Library/PackageCache')
    if not path.exists():
        for rel in groups:
            shutil.copytree(seed/rel, path/rel)
    write_frozen(path/'.e37-spot.json', {'seed':str(seed), 'frozen_code':source['code']})
    for rel, digest in source['source'].items():
        if sha((path/rel).read_bytes()) != digest:
            raise ValueError(f'Disposable project does not match E32 final source: {rel}')


def run(unity, project, folder, tag, cases, arms, source):
    out = folder/tag
    out.mkdir(parents=True, exist_ok=True)
    job = out/'job.json'
    write_frozen(job, dict(cases=list(cases.values()), arms=arms, source_sha256=source, e30LocalAssets=True))
    if not (out/'process.json').is_file():
        if any((out/'arms'/a['id']/'result.json').exists() for a in arms):
            raise ValueError(f'Existing unmanaged/native partial Spot receipts in {out}; retain them and inspect before replay')
        log = out/'unity.log'
        cmd = [str(unity), '-batchmode', '-force-d3d11', '-job-worker-count', '4',
               '-projectPath', str(project), '-executeMethod', 'LightingMvp.Editor.NativeRecoveryExperiment.BatchRun',
               '-bbCase', 'e27-run', '-bbE27Job', str(job), '-bbOutput', str(out),
               '-bbE25Inputs', str(out/'inputs'), '-bbE28Targets', str(folder/'targets'),
               '-bbE20Branch', 'blackbox', '-bbE20BaseCommit', L0, '-logFile', str(log)]
        print(f'{tag}: two frozen historical C3-A controls; {log}', flush=True)
        start = time.perf_counter()
        process = subprocess.run(cmd, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        binary = {p.name:sha(p.read_bytes()) for p in sorted((project/'Library/ScriptAssemblies').glob('Assembly-CSharp*.dll'))}
        write_frozen(out/'process.json', dict(return_code=process.returncode, wall_seconds=time.perf_counter()-start, assemblies=binary))
        process.check_returncode()
    if json.loads((out/'process.json').read_bytes())['return_code'] != 0:
        raise ValueError(f'Native Spot runner failed; see {out}')


def native_receipt(folder, case):
    c = json.loads((folder/'result.json').read_bytes())
    sc = json.loads((folder/'scene.json').read_bytes())
    # Preserve the E32-O archive deserialization check (<=4e-16 on theta).
    # This is not a tolerance on the actual Float32 lamp state or model.
    same_archive_state = all(np.allclose(c[k],case[k],atol=4e-16,rtol=0) for k in ('initial','truth'))
    if c['status'] != 'completed' or c['targetSha256'] != case['target_sha256'] or not same_archive_state:
        raise ValueError(f'Unexpected frozen native Spot result: {folder}')
    if not (0 < c['optimizationSeconds'] <= 300 and c['e31BudgetSeconds'] == 300):
        raise ValueError(f'Unexpected budget: {folder}')
    ctr = (folder/'e37-center.txt').read_text().splitlines()
    raw = (folder/'e37-center.rgb').read_bytes()
    if sha(raw) != ctr[1]:
        raise ValueError(f'First native Spot RGB does not match its receipt: {folder}')
    models = (folder/'e37-model.txt').read_text().splitlines()
    j = (folder/'e37-columns.txt').read_text().splitlines()
    trials = [r for r in rows((folder/'branch-trace.csv').read_bytes()) if r['accepted']=='1']
    repeats, logs = (rows((folder/n).read_bytes()) for n in ('e32-target-repeat.csv', 'e37-gt-log.csv'))
    retakes = []
    for a,b in zip(repeats, logs, strict=True):
        if a['view'] != b['view']:
            raise ValueError('GT view mismatch')
        retakes.append(dict(view=a['view'], target_hash=a['frozen_hash'], first_hash=a['first_hash'], second_hash=a['second_hash'],
                            # The historical native Compare receipt is squared relative L2.
                            first_raw_relative_l2=float(np.sqrt(float(a['first_raw']))),
                            repeat_raw_relative_l2=float(np.sqrt(float(a['repeat_raw']))),
                            frozen_F=float(b['frozen_F']), repeat_F=float(b['repeat_F']), scale=float(a['scale'])))
    return c, sc, ctr, models, j, trials, retakes


def report(folder, cases):
    def same(a,b):
        return abs(a-b) <= ATOL+RTOL*max(abs(a),abs(b))
    pairs, retakes = [], []
    for name, case in cases.items():
        pa, sa, ca, ma, ja, ta, ra = native_receipt(folder/'O0/arms'/name, case)
        pb, sb, cb, mb, jb, tb, rb = native_receipt(folder/'O1/arms'/name, case)
        gram, bad_gram = model_delta(ma[0],mb[0])
        gradient, bad_grad = model_delta(ma[1],mb[1])
        ca_path, cb_path = [folder/tag/'arms'/name/'e37-center.rgb' for tag in ('O0','O1')]
        a,b = [np.frombuffer(p.read_bytes(), dtype='<f4').astype('float64') for p in (ca_path,cb_path)]
        raw_l2 = np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)
        captures = []
        for r0,r1 in zip(ra,rb,strict=True):
            if r0['view'] != r1['view'] or r0['target_hash'] != r1['target_hash']:
                raise ValueError('Spot target view changed')
            gt_a, gt_b = [(folder/tag/'arms'/name/f"e37-gt-{r0['view']}-first.rgb").read_bytes() for tag in ('O0','O1')]
            if sha(gt_a) != r0['first_hash'] or sha(gt_b) != r1['first_hash']:
                raise ValueError('Spot GT raw payload differs from its native receipt')
            x,y = [np.frombuffer(blob,dtype='<f4').astype('float64') for blob in (gt_a,gt_b)]
            cross_raw = np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12)
            cross_log_delta = abs(r0['frozen_F']-r1['frozen_F'])
            cross_pass = cross_raw<=1e-5 and cross_log_delta<=1e-10
            captures.append(cross_pass)
            # Both native processes scored their fresh GT against the same immutable target.
            # Zero residual is not presumed. Validate per-process repeat and archive-relative gates.
            for tag,r in [('O0',r0),('O1',r1)]:
                ok = max(r['first_raw_relative_l2'],r['repeat_raw_relative_l2'])<=1e-5 and max(r['frozen_F'],r['repeat_F'],abs(r['frozen_F']-r['repeat_F']))<=1e-10
                captures.append(ok)
                retakes.append(dict(case=name, backend=tag, **r, cross_raw=cross_raw,
                                    cross_log_F_delta=cross_log_delta, passed=ok and cross_pass))
        configs = ('unity','urp','graphics','colorSpace','boundsMin','boundsMax','lamps',
                   'scene','renderer','width','height','gpu','bakedGi','realtimeGi')
        cameras = [(folder/tag/'arms'/name/'observation-cameras.csv').read_bytes() for tag in ('O0','O1')]
        receipts = ('stop', 'cameras', 'models', 'accepted')
        stats = dict(native_config_same=all(sa[k]==sb[k] for k in configs) and cameras[0]==cameras[1], gt_pass=all(captures), float32_lamps_same=ca[0]==cb[0],
                     first_frames_same=ca[1]==cb[1], first_F_same=same(float(ca[2]),float(cb[2])), scale_same=ca[3]==cb[3],
                     exact_columns=(ja==jb and bool(ja)), gram_pass=(bad_gram==0), gradient_pass=(bad_grad==0), stencil_steps_same=ma[2:]==mb[2:],
                     accepted_same=ta==tb, stop_counts_same=all(pa[k]==pb[k] for k in receipts), final_same=pa['final']==pb['final'])
        result = {}
        for backend, r, s in [('O0',pa,sa),('O1',pb,sb)]:
            physical = physical_matching(case,r['final'],s)['same_type_full_pass']
            result.update({f'outcome_{backend}':'physical_recovery' if physical else 'descent_no_recovery' if r['loss']<r['initialLoss'] else 'completed_no_descent',
                           f'stop_{backend}':r['stop'], f'initial_F_{backend}':r['initialLoss'], f'final_F_{backend}':r['loss'],
                           f'seconds_{backend}':r['optimizationSeconds'], f'images_{backend}':r['cameras']})
        pairs.append(dict(case=name, status='completed_pass' if all(stats.values()) else 'completed_fail', **stats,
                          first_raw_relative_l2=raw_l2, exact_cols=sum(a==b for a,b in zip(ja,jb,strict=True)), total_cols=len(ja),
                          gram_max_abs=gram, gram_outside=bad_gram, gradient_max_abs=gradient, gradient_outside=bad_grad, **result))
    csv_out(folder/'spot-parity.csv',pairs)
    csv_out(folder/'spot-gt.csv',retakes)
    for r in pairs:
        print(r,flush=True)
    return all(r['status']=='completed_pass' for r in pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed-project',type=Path,default=ROOT/'tmp/e32-o/project')
    p.add_argument('--unity',type=Path,default=UNITY)
    p.add_argument('--frozen-targets',type=Path,default=ROOT/'tmp/e32-o/native/targets')
    p.add_argument('--stage-only',action='store_true')
    a = p.parse_args()
    folder = WORK/'p0r-spot'
    project = folder/'project'
    manifest = json.loads((DOC/'manifest.json').read_bytes())
    cases, arms, source = install_inputs(folder, manifest, a.frozen_targets)
    project_copy(a.seed_project.resolve(),project,source)
    patched = {EDITOR+'E27Search.cs':patched_search, EDITOR+'E32Input.cs':patched_input}
    originals = {rel:(project/rel).read_bytes() for rel in (*patched, SOLVER.removeprefix('Light/'))}
    extra = project/EXTRA.removeprefix('Light/')
    if extra.exists() or extra.with_suffix('.cs.meta').exists():
        raise ValueError('Unexpected E36 active-set source in E32 editor')
    l0 = git('show',f'{L0}:{SOLVER}')
    if originals[SOLVER.removeprefix('Light/')].replace(b'\r\n',b'\n') != l0.replace(b'\r\n',b'\n'):
        raise ValueError('Spot O0 is not the frozen L0 solver')
    changes = {rel:edit(originals[rel]) for rel,edit in patched.items()}
    o1, active = [git('show',f'{U0}:{rel}') for rel in (SOLVER,EXTRA)]
    write_frozen(folder/'protocol.json',dict(cases=cases, arms=arms, e32_host=source, l0=L0, u0=U0, budget_s=300,
                 scope='E32-O E27/E31 C3-A common host Runtime crossover; E36-O editor entry still separate',
                 opt_source={rel:sha(code) for rel,code in changes.items()}, runtime={'O0':sha(l0),'O1':sha(o1),'extra_source':sha(active)}, atol=ATOL,rtol=RTOL))
    if a.stage_only:
        print('Frozen historical C3-A inputs and project checked',flush=True)
        return
    try:
        for rel,code in changes.items():
            (project/rel).write_bytes(code)
        for tag in ('O0','O1'):
            if tag=='O1':
                (project/SOLVER.removeprefix('Light/')).write_bytes(o1)
                extra.write_bytes(active)
            trace_source = {rel:sha(code) for rel,code in changes.items()} | {'runtime':sha(l0 if tag=='O0' else o1), 'E32-host':source['code']}
            run(a.unity,project,folder,tag,cases,arms,sha(json.dumps(trace_source,sort_keys=True).encode()))
    finally:
        for rel,code in originals.items():
            (project/rel).write_bytes(code)
        for path in (extra,extra.with_suffix('.cs.meta')):
            if path.is_file():
                if not path.resolve().is_relative_to(project.resolve()):
                    raise ValueError(f'Unexpected active set path: {path}')
                path.unlink()
    if not report(folder,cases):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
