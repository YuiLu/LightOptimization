"""Re-run the frozen E31 controls and evaluate E37 results outside the solver."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

import blackbox_e32c as native
from blackbox_e32c_metrics import rig_hash
from blackbox_e34c import put
import blackbox_e36c_inputs as e36plan
from blackbox_e36c_native import fmap, scale
from blackbox_e36c_trials import relative_metrics
import blackbox_e37_handoff as handoff
import blackbox_e37_inputs as plan

POINT_MODES = ('base','base-repeat','default','explicit','experimental','source')
S0_KEYS = ('room256-3319','complex512-3301')


@contextmanager
def frozen_candidate(args):
    """Compile the unintegrated Candidate implementations in the same Unity project."""
    backups = {}
    root=args.project/'Assets/LightingMvp'
    repo='Light/Assets/LightingMvp/'
    frozen=set(plan.git('ls-tree','-r','--name-only',plan.BASE,'--',repo).decode().splitlines())
    reference=plan.git('diff','--name-only',plan.L0,plan.SOURCE,'--',repo).decode().splitlines()
    only_o=[root/name.removeprefix(repo) for name in reference if name not in frozen and name.endswith('.cs')]
    generated=sorted((root/'Editor').glob('E37*.cs'))+sorted((root/'Runtime').glob('E37*.cs'))+sorted((root/'Runtime').glob('E36Versioned*.cs'))
    try:
        for path in [*generated,*only_o]:
            if path.is_file():
                backups[path]=path.read_bytes()
                path.write_bytes(b'// Temporarily disabled during scoped E31 reference replay.\n')
        for name in ('E32CandidateExperiment.cs','E32CandidateLm.cs'):
            path=root/'Editor'/name
            backups[path]=path.read_bytes()
            path.write_bytes(plan.git('show',f'{plan.BASE}:Light/Assets/LightingMvp/Editor/{name}'))
        yield
    finally:
        for path,data in backups.items():
            path.write_bytes(data)


def point_path(args, ident, fixture, mode):
    parent = args.work/'blind'
    role = fixture['role']
    if mode in ('base','base-repeat'):
        return parent/f'{mode}-{role}'/ident
    tag = 'source' if mode=='source' else 'integrated'
    return parent/f'{tag}-{role}'/f'{ident}-{mode}'


def independent(args, ref, truth):
    evidence={}
    jobs={}
    scope=args.work/'evaluator'
    for ident,fixture in ref['runs'].items():
        t=fixture['task']
        case=t['case_id']
        for mode in POINT_MODES:
            folder=point_path(args,ident,fixture,mode)
            result=native.load(folder/'result.json')
            for phase in ('initial','final'):
                rig=result[phase]
                key=case+'-'+rig_hash(rig)[:18]
                job=dict(plan.public_scope(t),id=key,views=ref['held'][case]['views'],rig=rig)
                if 'external_scene' in t:
                    job['external_scene']=t['external_scene']
                jobs[key]=job
                evidence[f'{ident}/{mode}/{phase}']=key
    out=native.call(args,scope,'point-held','e36-frame',list(jobs.values()))
    evaluation={}
    for key,job in jobs.items():
        case=job['case_id']
        folder=scope/'held'/case
        path=out/key
        scene=native.load(path/'scene.json')
        target_scene=native.load(folder/'scene.json')
        for field in ('scene_hash','camera_ids','renderer_hash','pipeline_hash'):
            if scene[field]!=target_scene[field]:
                raise ValueError(f'Held-out {field} differs for {key}')
        capture=native.load(path/'capture.json')
        if capture['frame_hash']!=native.sha_file(path/'pixels.rgb'):
            raise ValueError(f'Held-out pixel digest failed for {key}')
        count=len(job['views'])
        target=fmap(folder/'pixels.rgb',1,count)[0]
        image=fmap(path/'pixels.rgb',1,count)[0]
        scales=[scale(t) for t in target]
        result=relative_metrics(target,image,scales)
        raw,log,display=(result[name] for name in ('raw','log','display'))
        evaluation[key]=dict(rig_hash=rig_hash(job['rig']), target_hash=ref['held'][case]['target_hash'],
            **handoff.physical(truth[case],job['rig']), raw_nrmse=float(np.mean(raw)), log_nrmse=float(np.mean(log)),
            display_nrmse=float(np.mean(display)), views=job['views'], raw_views=list(map(float,raw)),
            log_views=list(map(float,log)), display_views=list(map(float,display)), capture=capture)
    native.dump(scope/'point-held-index.json',dict(lookup=evidence,measurements=evaluation))


def repeat_start(args,ref):
    """Capture the same decoded L0 start twice in each of two editor launches."""
    jobs=[]
    for ident,fixture in ref['runs'].items():
        task=fixture['task']
        path=point_path(args,ident,fixture,'base')
        first=handoff.first_native(path)
        job=dict(plan.public_scope(task),rig=handoff.decode_rig(bytes.fromhex(first['xyzI_f32le_hex'])),e36_repeats=1)
        if 'external_scene' in task:
            job['external_scene']=task['external_scene']
        jobs.append(job)
    for tag in ('first','second'):
        native.call(args,args.work/'evaluator',f'fixed-l0-start-{tag}','e36-frame',jobs)


def s0(args):
    folder=plan.ROOT/'results/e36c'
    if not all((folder/'blind/A-dictionaries'/key/'olat.f32').is_file() for key in S0_KEYS):
        raise ValueError('S0 regression requires the locally acquired full E36-C native OLAT dictionaries')
    old=native.load(folder/'blind/R-native-S0.json')['tasks']
    job=[t for t in old if t['id'] in S0_KEYS]
    out=native.call(args,folder/'blind','E37-integrated-S0','e36-s0-regression',job)
    with zipfile.ZipFile(plan.pinned('blackbox-e36-c','native-receipts.zip')) as z:
        reference={r['pool']:r for r in json.loads(z.read('R-native-S0.json'))}
    results=[]
    for key in S0_KEYS:
        rows=native.table(out/key/'baseline.csv')
        ref=folder/'blind/R-native-S0'/key/'baseline.csv'
        expected=native.table(ref)
        proof=native.load(args.work/'frozen-inputs.json')['handoff']
        start=next(v['start'] for v in proof.values() if v.get('start',{}).get('pool')==key)
        actual=[int(r['id']) for r in rows]
        amplitudes=np.abs(np.asarray([r['intensity'] for r in rows],dtype=float)-[r['intensity'] for r in start['rig_native_parameters']])
        results.append(dict(pool=key,same_ids=actual==reference[key]['native_ids']==start['candidate_position_ids'],
            max_power_delta=float(amplitudes.max()), bitwise=(out/key/'baseline.csv').read_bytes()==ref.read_bytes(),
            selection_sha256=native.sha_file(out/key/'baseline.csv'), expected_replay_ids=[int(r['id']) for r in expected]))
    native.dump(args.work/'S0-regression.json',results)


def stage(args):
    folder=plan.ROOT/'results/e36c'
    pools=native.load(folder/'inputs.json')
    truth=native.load(folder/'evaluator/gt.json')
    item=pools['pools']['stage256-3433']
    put(args.work/'evaluator/stage-target.rgb',(folder/'blind/targets'/f'{item["case"]}.rgb').read_bytes())
    for idx, count in enumerate((3,1,1)):
        job=e36plan.job(item['config'],'stage256-3433',item['case'],rig=truth[item['case']],seed=item['seed'],
                       e36_repeats=count,pool_override=[item['positions'][i] for i in e36plan.REPEAT_IDS])
        native.call(args,args.work/'evaluator',f'stage-repeat-{idx}','e36-repeat',[job])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actions',nargs='+',choices=('smoke','baseline-repeat','held','s0','stage','handoff','handoff-smoke',
                                             'handoff-all','handoff-diagnostic','fixed-start','mixed-eval'))
    p.add_argument('--work',type=Path,default=plan.WORK)
    p.add_argument('--report',type=Path,default=plan.REPORT)
    p.add_argument('--project',type=Path,default=native.PROJECT)
    p.add_argument('--unity',type=Path,default=native.LOCAL_UNITY)
    p.add_argument('--spec',type=Path)
    args=p.parse_args()
    ref,truth=plan.prepare(args)

    def smoke():
        plan.run_integration(args,ref)
        plan.repeat_targets(args,ref,truth,'integrated')

    def baseline_repeat():
        with frozen_candidate(args):
            plan.run_candidate(args,ref,'base-repeat')

    def replay(ids=None,diagnostic=False):
        args.pack=None
        args.id=ids
        args.diagnostic_pack=args.report/'independent-evaluator.zip' if diagnostic else None
        for args.backend in plan.MODES:
            handoff.replay(args)

    from blackbox_e37_typed import evaluate
    actions={'smoke':smoke,'baseline-repeat':baseline_repeat,'held':lambda:independent(args,ref,truth),
        's0':lambda:s0(args),'stage':lambda:stage(args),'handoff':lambda:handoff.package(args),
        'handoff-smoke':lambda:replay(['room-3337','complex-3319']),'handoff-all':replay,
        'handoff-diagnostic':lambda:replay(['room-3337-N5'],diagnostic=True),'fixed-start':lambda:repeat_start(args,ref),
        'mixed-eval':lambda:evaluate(args,args.work/'typed')}
    failures=[]
    for name in args.actions:
        try:
            print(f'Running E37 {name}',flush=True)
            actions[name]()
        except (ValueError,OSError,RuntimeError,subprocess.CalledProcessError) as exc:
            print(f'E37 {name} failed: {exc}',flush=True)
            failures.append(name)
    if failures:
        raise SystemExit(f'Failed E37 scopes: {", ".join(failures)}')


if __name__=='__main__':
    main()
