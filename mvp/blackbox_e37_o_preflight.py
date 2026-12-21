"""E37-O native input preflight; no optimizer is run by this entry point."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'tmp/e37-o'
CANDIDATE = '0b04f0d2e565dde982a57d5bfba652fe8a9f099b'
L0 = '96457d7a56842b6a8d0c1bdfe38dc11fab444c65'
U0 = '157f026cc7e1e31a0022bc033cefb64ff16417a7'
UNITY = Path('E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe')
PUBLISH = 'docs/blackbox-e36-c'
SCENES = ('room', 'complex')
REPEAT = {'raw_relative_l2_max': 1e-5, 'log_F_delta_max': 1e-10}
VIEWS = (0, 3, 4)
CHANNELS = 448 * 256 * 3


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def write_frozen(path, data):
    blob = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    if path.exists() and path.read_bytes() != blob:
        raise ValueError(f'Frozen file is different: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(blob)


def member(rev, file, name):
    with zipfile.ZipFile(io.BytesIO(git('show', f'{rev}:{file}'))) as z:
        return z.read(name)


def read_bytes(path, data):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError(f'Frozen bytes differ: {path}')
    return path


def read_locked(z, meta, name):
    value = z.read(name)
    expected = meta[name]['sha256']
    if sha(value) != expected:
        raise ValueError(f'Bad published member digest: {name}')
    return value


def stage_candidate(work):
    path = work / 'candidate-inputs'
    payload = git('archive', '--format=zip', CANDIDATE, 'mvp', 'Light/Assets/LightingMvp',
                  'Light/ProjectSettings', 'Light/Packages')
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for name in z.namelist():
            if not name.endswith('/'):
                read_bytes(path / name, z.read(name))
    return path


def stage_project(work, candidate, asset_project):
    """Assemble a disposable project, never change the working Unity project."""
    project = work / 'preflight-project'
    sentinel = project / '.e37-preflight.json'
    if not sentinel.exists():
        if project.exists():
            raise ValueError(f'Refusing to reuse uninitialized project: {project}')
        # E36-O staged these exact native scenes from the published E30 assets.
        shutil.copytree(asset_project / 'Assets', project / 'Assets',
                        ignore=shutil.ignore_patterns('LightingMvp', 'LightingMvp.meta'))
        for name in ('Assets/LightingMvp', 'Packages', 'ProjectSettings'):
            shutil.copytree(candidate / 'Light' / name, project / name)
        package_cache = asset_project / 'Library/PackageCache'
        if package_cache.is_dir():
            shutil.copytree(package_cache, project / 'Library/PackageCache')
    else:
        if (project / 'Temp/UnityLockfile').exists():
            raise ValueError('Experimental editor is not unlocked')
        for file in (candidate / 'Light/Assets/LightingMvp').rglob('*'):
            if file.is_file() and not file.name.endswith('.meta'):
                if (project / file.relative_to(candidate / 'Light')).read_bytes() != file.read_bytes():
                    raise ValueError(f'Staged Candidate source changed: {file.name}')
    write_frozen(sentinel, {'candidate': CANDIDATE, 'asset_project': str(asset_project)})
    return project


def frames(data):
    x = np.frombuffer(data, dtype='<f4').astype(np.float64)
    if len(x) != CHANNELS or not np.isfinite(x).all():
        raise ValueError('Invalid native RGB32F frame')
    return x


def compare(reference, trial, target):
    a, b, t = map(frames, (reference, trial, target))
    positive = t[t > 0]
    if not len(positive):
        raise ValueError('Reference target has no positive energy')
    k = int(np.ceil(.90 * len(positive))) - 1
    scale = max(1e-8, float(np.partition(positive, k)[k]))
    la, lb, lt = (np.copysign(np.log1p(np.abs(x) / scale), x) for x in (a, b, t))
    da, db = la - lt, lb - lt
    div = lt @ lt + 1e-12
    fa, fb = float((da @ da) / div), float((db @ db) / div)
    raw = float(np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-12))
    delta = abs(fa - fb)
    return dict(raw_relative_l2=raw, log_F_delta=delta, reference_F=fa, trial_F=fb,
                reference_sha256=sha(reference), trial_sha256=sha(trial), target_sha256=sha(target),
                bitwise_identical=reference == trial, scale=scale,
                passed=raw <= REPEAT['raw_relative_l2_max'] and delta <= REPEAT['log_F_delta_max'])


def load_candidate_inputs(work):
    names = ['optimizer-blind-handoff.zip', 'independent-evaluator.zip']
    out = work / 'preflight-evaluator/archives'
    for name in names:
        blob = git('show', f'{CANDIDATE}:{PUBLISH}/{name}')
        # The git revision pins the archive even if it predates an archive index.
        read_bytes(out / name, blob)
    archives = {name: sha((out / name).read_bytes()) for name in names}
    inputs = {}
    with zipfile.ZipFile(out / names[0]) as b, zipfile.ZipFile(out / names[1]) as e:
        truth = json.loads(e.read('gt.json'))
        replay = json.loads(b.read('l0-replay.json'))['tasks']
        for scene in SCENES:
            case = f'e33-{scene}-seven'
            published = next(t for t in replay if t['case_id'] == case and t['views'] == [0])
            held = json.loads(e.read(f'held/{case}/scene.json'))
            views = tuple(c['id'] for c in held['camera_ids'])
            if views != VIEWS[1:]:
                raise ValueError(f'Unexpected held-out ID: {case}/{views}')
            target = [b.read(f'targets/{case}.rgb'), e.read(f'held/{case}/pixels.rgb')]
            expected = [published['target_hash'], json.loads(e.read(f'held/{case}/render.json'))['target_hash']]
            if [sha(x) for x in target] != expected or len(truth[case]) != 7:
                raise ValueError(f'Frozen target or rig mismatch: {case}')
            if len(target[1]) != len(views) * CHANNELS * 4:
                raise ValueError(f'Invalid held-out frame length: {case}')
            split = [target[0], *(target[1][j:j+CHANNELS*4] for j in range(0, len(target[1]), CHANNELS*4))]
            inputs[scene] = dict(case=case, gt=truth[case], targets=split, scene_hash=published['scene_hash'],
                                 held_scene=held)
    return inputs, archives


def scene_identity(scene, view):
    keys = ('scene_hash', 'pipeline_hash', 'renderer_hash', 'unity', 'urp', 'color_space',
            'target_format', 'width', 'height', 'render_scale', 'hdr', 'post_processing',
            'taa', 'auto_exposure', 'baked_gi', 'realtime_gi', 'range', 'shadow_bias',
            'shadow_normal_bias', 'ambient', 'ambient_mode', 'fixed_color', 'min', 'max')
    return {**{k: scene[k] for k in keys}, 'camera': next(x for x in scene['camera_ids'] if x['id'] == view)}


def preflight(args):
    work = args.work.resolve()
    if not work.is_relative_to((ROOT / 'tmp/e37-o').resolve()):
        raise ValueError('Use a work directory below tmp/e37-o')
    native = work / 'preflight-evaluator'
    inputs, archives = load_candidate_inputs(work)
    # Freeze this before invoking Unity. Targets are never replaced by the retakes.
    tasks = [dict(id=f'r-{scene}-v{v}', case_id=item['case'], k=7, scene=scene,
                  scene_hash=item['scene_hash'], rig=item['gt'], views=[v], e36_repeats=1)
             for scene, item in inputs.items() for v in VIEWS]
    protocol = dict(experiment='E37-O', stage='P0-R native Point GT preflight',
                    requirements_sha256=sha(args.spec.read_bytes()), references=dict(candidate=CANDIDATE, l0=L0, u0=U0),
                    runner_sha256=sha(Path(__file__).read_bytes()), archives=archives, configs=tasks,
                    repeat=REPEAT, processes=3, same_process_retakes=2,
                    target_sha256={s: [sha(f) for f in i['targets']] for s, i in inputs.items()},
                    archived_stage_3433='blocked; historical instability not retested')
    write_frozen(native / 'protocol.json', protocol)
    candidate = stage_candidate(work)
    project = stage_project(work, candidate, args.asset_project.resolve())
    sys.path.insert(0, str(candidate / 'mvp'))
    try:
        import blackbox_e32c as c
        locations = [c.call(SimpleNamespace(project=project, unity=args.unity.resolve()),
                            native, f'gt-repeat-{i}', 'e36-frame', tasks) for i in range(3)]
    finally:
        sys.path.pop(0)
    rows = []
    for task in tasks:
        v = task['views'][0]
        item = inputs[task['scene']]
        target = item['targets'][VIEWS.index(v)]
        folders = [p / task['id'] for p in locations]
        reference = (folders[0] / 'pixels.rgb').read_bytes()
        scene0 = scene_identity(json.loads((folders[0] / 'scene.json').read_bytes()), v)
        for idx, folder in enumerate(folders):
            retake = (folder / 'pixels.rgb').read_bytes()
            repeated = (folder / 'repeat.rgb').read_bytes()
            settings = scene_identity(json.loads((folder / 'scene.json').read_bytes()), v)
            if settings != scene0:
                raise ValueError(f'Render setting drift between sessions: {folder}')
            for kind, a, b in [('target', target, retake), ('same_process', retake, repeated),
                               *([('cross_process', reference, retake)] if idx else [])]:
                row = dict(scene=task['scene'], task=task['id'], view=v, process=idx, comparison=kind,
                           **compare(a, b, target))
                rows.append(row)
    with (native / 'repeat-audit.csv').open('w', newline='', encoding='utf-8') as f:
        csv_out = csv.DictWriter(f, fieldnames=list(rows[0]))
        csv_out.writeheader()
        csv_out.writerows(rows)
    n = sum(row['passed'] for row in rows)
    print(f'{n}/{len(rows)} native Point repeat comparisons passed', flush=True)
    if n != len(rows):
        raise SystemExit(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--work', type=Path, default=WORK)
    p.add_argument('--unity', type=Path, default=UNITY)
    p.add_argument('--asset-project', type=Path, default=ROOT / 'tmp/e36-o/project')
    preflight(p.parse_args())


if __name__ == '__main__':
    main()
