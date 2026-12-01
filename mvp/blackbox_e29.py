"""E29 preregistration and resumable Unity Native batch orchestration."""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import zipfile
from pathlib import Path

from blackbox_e24 import ROOT, manifest as project_manifest
from blackbox_e25 import references
from blackbox_e26 import digest, dump, read
from blackbox_e27 import archived
from blackbox_e28 import matrix as e28_matrix, PUBLISH as E28
from blackbox_e29_analysis import decide

BASE = 'c13bc337be5b04d59d4b1964250ed61fd27a2df7'
SEEDS = (1701, 1709, 1723)
A = ('CF-O', 'WF35', 'color-full-4211-xyziuv', 'C13', 'C16', 'complex-double-C-p2', 'complex-mix-p1', 'complex-mix-C-p2')
SNAP = ('WF35', 'CF-O', 'complex-mix-p1')
MIX = ('complex-mix-p1', 'complex-mix-p2', 'complex-mix-C-p1', 'complex-mix-C-p2')
CONE = ('complex-cones-L2', 'complex-cones-L5')
SPOT = (*A[5:], *CONE, 'complex-S3-C-L2-p1')
D = ('OK20', 'color-full-911-xyziuv', 'complex-GT-P42', *[A[i] for i in (1, 6, 7)])
E = ('OK20', 'W35-2003', 'color-full-911-xyziuv', 'room-GT-P42', 'L6-I', *A[1:5], A[6], 'classroom-GT-P35')
F = ('complex-GT-P28', 'room-GT-P35', 'complex-GT-P42')
G = ('OK20', 'W35-2003', 'color-full-911-xyziuv', 'complex-S2-L2-p1', 'complex-S2-L5-p2', A[6], A[7])
PROJECT = ROOT / 'tmp/e24-work/project'
OUT = ROOT / 'tmp/e29'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def subset(c, ident, active, axes=None):
    """Keep native rig encoding; only selected physical components start perturbed."""
    active = list(active)
    pattern = [''] * 7
    widths = {'original': 0, 'white': 1, 'colored': 2}
    colors = c['e28Colors']; spots = c['e28Spots']; truth = c['truth']
    initial = truth.copy(); color = 28; direction_start = 28 + sum(widths[x] for x in colors)
    for l in range(7):
        if l in active:
            pattern[l] = c['e28Axes'][l] if axes is None else axes
            p = pattern[l]
            index = {x: [4*l+i] for i, x in enumerate('xyzi')}
            index.update(t=[color], u=[color], v=[color+1])
            if l in spots:
                k = direction_start + 5 * spots.index(l)
                index.update(a=range(k,k+3), b=range(k,k+3), o=[k+3], n=[k+4])
            for x in p:
                for i in index[x]:
                    initial[i] = c['initial'][i]
        color += widths[colors[l]]
    return dict(c, id=ident, active=active, e28Axes=pattern, initial=initial)


def build_inputs(source, historical):
    cases, _ = e28_matrix()
    scene_paths = {'room': 'Assets/Scenes/UrpNativeRoom.unity', 'classroom': 'Assets/ClassroomScale/room.bytes',
                   'complex': 'Assets/Scenes/UrpNativeComplexRoom.unity'}
    assets = digest({k:v for k,v in source.items() if not k.startswith('Assets/LightingMvp')})
    keys = ('scene','target','mode','truth','e28Transform','e28Spots','e28Colors','e28GtSeed','e28Overlap','e28Fixture')
    base = set((*A,*MIX,*CONE,*SPOT,*D,*E,*F,*G,'new-4211','L6-S','complex-double-p4'))
    base.update(a['case'] for a in e28_matrix()[1] if a['policy']=='e28-spot-audit')
    base.update(('complex-mix-W-p1','complex-mix-W-p2','complex-mix-split-p1','complex-mix-split-p2'))
    out = {}
    for name in sorted(base):
        c = cases[name].copy()
        recipe = digest([assets,{k:c.get(k) for k in keys}])
        if c.get('e28Fixture'):
            fixture_path = historical/'targets/fixtures'/name/'fixture.json'
            if not fixture_path.exists() and name.startswith(('complex-mix-W-', 'complex-mix-split-')):
                out[name] = dict(c, e28Target=recipe, scene_sha256=source[scene_paths[c['scene']]], origin='registered E28 fixture recipe')
                continue
            fixture = read(fixture_path)
            if fixture['e28Target'] != recipe or fixture.get('e28Failure'):
                # E28 revisions may keep an unchanged, independently hashed asset-based recipe.
                raise ValueError(f'Fixture or assets do not match the historical target recipe: {name} {recipe} != {fixture["e28Target"]}')
            c.update(initial=fixture['initial'], truth=fixture['truth'])
        c.update(e28Target=recipe, e28Fixture='', scene_sha256=source[scene_paths[c['scene']]], origin='E28')
        out[name] = c
    return out


def matrix(cases):
    arms = []
    equivalent = {}
    def put(stage, name, label, *, policy='e28-base', method=None, cap=4725, seed=0, gate='', share=False, **options):
        c = cases[name]
        method = method or ('Off' if c['target']=='Off' else 'C3')
        a = dict(id=f'{stage}-{name}-{label}' + (f'-s{seed}' if seed else ''), stage=stage, case=name, label=label, cap=cap, seed=seed,
                 policy=policy, method=method, e28=True,
                 e28AnchorDirection=options.pop('e28AnchorDirection',method == 'C3' and bool(c.get('e28Spots'))),
                 e28AnchorCones=options.pop('e28AnchorCones',False),
                 gpu=options.pop('gpu',method == 'C3' and not c.get('e28Spots') and not c.get('e29RenderMap')), **options)
        identity = digest({k:v for k,v in a.items() if k not in ('stage','id','label','e28Save')})
        a['gate'] = gate
        if share and identity in equivalent:
            a['reuse'] = equivalent[identity]
        elif share:
            equivalent[identity] = a['id']
        arms.append(a)
        return a
    def b(stage, name, label, **opts):
        return put(stage, name, label, share=True, **opts)
    def hybrid(stage, name, label, **opts):
        return b(stage, name, label, policy='e28-hybrid', branch_models=3, **opts)
    for name in ('OK20','W35-2003','color-full-911-xyziuv','WF35','new-4211',A[2],'L6-I','L6-S','complex-S2-L2-p1','complex-S2-L5-p2'):
        cap = 1500 if name.startswith('complex-S') else 4725
        b('R',name,'baseline', cap=cap, e28Save=name in ('OK20','complex-S2-L2-p1'))
        if name in ('WF35','new-4211',A[2]): hybrid('R',name,'B4',e28Save=name=='WF35')
        if name in ('L6-I','L6-S'):
            put('R',name,'short-views',policy='e28-legacy-branch',direct=name.endswith('-S'),e28Save=True)
    for name in A:
        b('A',name,'A0',e28Save=True)
        hybrid('A',name,'A1',e28Save=True)
        for seed in SEEDS:
            for label, prefix in (('A2',0),('A3',1410)):
                put('A',name,label,policy='e29-cma',seed=seed,e29Prefix=prefix,e29CmaCap=1890,e28Save=seed==1701)
            if name in SNAP:
                sub=name+'-A0-end'
                cases[sub]=dict(cases[name],id=sub,snapshot_of=f'A-{name}-A0',origin='E29 A0 terminal incumbent')
                put('A-snapshot',sub,'A2',policy='e29-cma',seed=seed,e29CmaCap=1890)
            if name!='CF-O':
                for cap in (1179,2835):
                    put('A-extension',name,f'A2-{cap}',policy='e29-cma',seed=seed,e29CmaCap=cap,gate='cma-budget-tail')
    for name in MIX:
        for group in ((0,1),(0,1,2),(0,1,2,4),tuple(range(7))):
            sub = name if len(group)==7 else name+'-L'+''.join(str(i+1) for i in group)
            if sub!=name: cases[sub]=subset(cases[name],sub,group)
            lb=b('C-ladder',sub,'C3-A',e28Save=True)
            bh=hybrid('C-ladder',sub,'B4',e28Save=True)
            for state, anchor in [('initial',None),('final-C3-A',lb),('final-B4',bh)]:
                fixed=f'{sub}-gram-{state}'
                cases[fixed]=dict(cases[sub],id=fixed,**({'snapshot_of':anchor['id']} if anchor else {}))
                put('C-Gram',fixed,'C3-A',policy='e29-spot-audit',gpu=False,e29State='ladder_'+state)
        for i in (0,1,2,4):
            sub=f'{name}-oracle-L{i+1}'; cases[sub]=subset(cases[name],sub,[i]); b('C-oracle',sub,'C3-A',cap=1500)
    for name in ('complex-double-p4',MIX[0],MIX[1],MIX[3],*CONE,SPOT[0]):
        sub=name+'-Off'; cases[sub]=dict(cases[name],id=sub,target='Off',e28Target=digest(['E29 Off',cases[name]['e28Target']]),origin='E29 recapture Off')
        if name in ('complex-double-p4',MIX[0],MIX[1],MIX[3]):
            b('C-off',sub,'Off',e28Save=True)
            if name==MIX[1]: b('C-off',sub,'Off-double',cap=9450)
    for name in CONE:
        for label, axes in zip(('C0','C1','C2','C3','inner-only'),('xyziab','xyziabo','xyziabn','xyziabon','n')):
            sub=name+'-'+label; cases[sub]=subset(cases[name],sub,cases[name]['active'],axes)
            for method in ('H1','C3'):
                b('C-cone',sub,method,cap=1500,method=method,e28AnchorCones=method=='C3',e28Save=True)
    for name in ('complex-mix-W-p1','complex-mix-W-p2','complex-mix-split-p1','complex-mix-split-p2'):
        for what,pol in [('C3-A','e28-base'),('B4','e28-hybrid')]: put('C-extension',name,what,policy=pol,branch_models=3,gate='seven-light-mixed')
    for name in (*D, 'OK20', 'CF-O'):
        control = name=='CF-O' or name=='OK20' and any(x['stage']=='D' and x['case']==name for x in arms)
        method = 'Off' if name=='CF-O' else 'H1' if control else 'C3'
        for j in range(3 if control else 4):
            b('D',name,method+f'-D{j}',method=method,**({'e29Secant':j,'policy':'e29-base'} if j else {}))
    for name in (A[6],A[7]):
        for j in (1,2,3): put('D-transport',name,f'D{j}',policy='e29-base',e29Secant=j,e29Transport=True,gate='point-secant-speedup')
    for name in E:
        cap=1500 if name=='L6-I' else 4725
        b('E',name,'E0',cap=cap,e29MeasureVisual=True)
        hybrid('E',name,'E1',cap=cap,e29MeasureVisual=True)
        for label, rule in [('E2','strict'),('E3','practical')]: hybrid('E',name,label,cap=cap,e29Visual=rule,e29MeasureVisual=True)
    put('E','L6-S','cdf-control',policy='e28-cdf',e28Window=16,e28Bins=16,e28Fraction=50)
    for name in (MIX[0],MIX[3]):
        put('E-cdf',name,'cdf',policy='e28-cdf',e28Window=16,e28Bins=16,e28Fraction=50,gate='l6-like-visibility')
    for name in F:
        ev='ev-0.5' if name=='room-GT-P35' else 'ev+0.5'
        put('F-gauge',name,'gauge',policy='e29-gauge')
        for j,(trans,mapping) in enumerate((('',''),(ev,''),(ev,ev),('wb',''),('wb','wb'),('display','display'),('display','display-clip'))):
            sub=name
            if trans:
                sub=name+'-F'+str(j)
                cases[sub]=dict(cases[name],id=sub,e28Transform=trans,e29RenderMap=mapping,
                      e28Target=digest(['E29 reference',cases[name]['e28Target'],trans]),origin='E29 transformed target')
            b('F',sub,'F'+str(j),**({'gpu':False,'e28Save':True} if j else {}))
    for name in G:
        repeats=3 if name in G[:3] else 1 if name in G[3:5] else 2
        for device in ('CPU','GPU'):
            for j in range(repeats):
                put('G-runtime',name,f'{device}-{j+1}',gpu=device=='GPU',policy='e28-timed',cap=1500 if name in G[3:5] else 4725)
    for name in SPOT:
        for state in ('initial','final','truth'):
            templ=cases[name]
            sub=f'{name}-at-{state}'
            baseline=f'C-cone-{name}-C3-C3' if name in CONE else f'B-baseline-{name}-C3-A' if name not in A else f'A-{name}-A0'
            cases[sub]=dict(templ,id=sub,initial=templ['truth'] if state=='truth' else templ['initial'],
                            **({'snapshot_of':baseline} if state=='final' else {}))
            if name not in A and name not in CONE and state=='initial': b('B-baseline',name,'C3-A',cap=1500)
            for model in ['H1','C3-A']+(['C3-H'] if name not in CONE and state!='truth' else [])+(['Cone-A'] if name in CONE else []):
                put('B',sub,model,method='H1' if model=='H1' else 'C3',policy='e29-spot-audit',cap=4725,gpu=False,
                    e28AnchorDirection=model in ('C3-A','Cone-A'),e28AnchorCones=model=='Cone-A',
                    e29Scan=(state=='final' and model in ('H1','C3-A') or state=='truth' and name!=SPOT[-1] and model=='H1'),
                    e29State=state)
            if name in (*CONE, SPOT[0]) and state!='final':
                cases[sub+'-Off']=dict(cases[name+'-Off'],id=sub+'-Off',initial=cases[sub]['initial'])
                put('B',sub+'-Off','Off',policy='e29-spot-audit',gpu=False,e29State=state)
    for name in SPOT:
        put('B-plane',name,'plane',e29Plane=True,cap=1500 if name in CONE or name==SPOT[-1] else 4725,gate='beam-plane-coupling')
    for name in CONE:
        for method in ('H1','C3'):
            sub=name+'-C3'
            put('C-ratio',sub,method,cap=1500,method=method,e28AnchorCones=method=='C3',e29ConeRatio=True,gate='cone-compensation')
    put('G-parity','OK20','point',policy='e28-parity',gpu=True, old_parity='F-OK20-parity')
    for old in e28_matrix()[1]:
        if old['policy']!='e28-spot-audit': continue
        name=old['case']; save=name.startswith('room-') or name in CONE
        put('G-parity',name,old['label'],policy=old['policy'],gpu=False,cap=1500,old_parity=old['id'],e29GpuPixels=save)
    for name in ('OK20','WF35',A[2],A[6],'CF-O'):
        opts = dict(policy='e29-cma',seed=1701,e29CmaCap=1890) if name=='CF-O' else dict(policy='e29-checkpoint')
        put('G-checkpoint',name,'continuous',e29Checkpoint='continuous',**opts)
        put('G-checkpoint',name,'restart',e29Checkpoint='cma_handoff' if name=='CF-O' else 'accepted' if name=='OK20' else 'difficult',**opts)
    targets=set()
    for name,c in list(cases.items()):
        k=c['e28Target']
        if k in targets or 'initial' not in c or c.get('snapshot_of'): continue
        targets.add(k)
        put('R-target',name,'gt-replay',policy='e29-replay-target',gpu=False)
    return arms



def same_baseline(a, old):
    if a['policy'] not in ('e28-base','e28-hybrid','e28-legacy-branch','e28-cdf') or old.get('stage') == '0':
        return False
    if a.get('e29MeasureVisual') or a['case'] != old['case']:
        return False
    def norm(x):
        defaults = dict(direct=False, gpu=False, e28AnchorDirection=False, e28AnchorCones=False, step_mm=20,
                        branch_models=3, selected='coord', e28AngleStep=1, e28Fraction=0, e28Window=0, e28Bins=0)
        return tuple(x.get(k) or v if type(v) is not bool else bool(x.get(k)) for k,v in defaults.items())
    return norm(a)==norm(old) and all(a[k]==old[k] for k in ('policy','cap','method','seed'))


def reuse_e28(cases, arms, historical):
    candidates = {}
    for p in sorted(historical.glob('frozen-*.json')):
        for old in read(p)['arms']:
            candidates[old['id']] = old
    training = 3*448*256*12
    with zipfile.ZipFile(E28/'frozen-baseline-train-targets.zip') as z:
        bundled = {name.removesuffix('.rgb'): hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist() if name.endswith('.rgb')}
    with zipfile.ZipFile(E28/'raw-parameters.zip') as z:
        members=set(z.namelist()); matched={}
        for a in arms:
            if a.get('reuse') or a['gate']: continue
            c=cases[a['case']]
            for aid, old in candidates.items():
                prefix=f'arms/{aid}/'; name=prefix+'result.json'
                if name not in members or prefix+'query-log.csv' not in members or not same_baseline(a,old): continue
                if any(old.get(k)!=c.get(k) for k in ('target_sha256','frames_sha256','initial_sha256','truth_sha256','scene_sha256')): continue
                r=json.loads(z.read(name))
                if r.get('status')!='completed' or r.get('sourceSha256')!=old.get('code_version') or r['cameras']>a['cap']: continue
                if r['targetSha256']!=c['target_sha256'] or r['initial']!=c['initial'] or r['truth']!=c['truth']: continue
                current=c['e28Target']
                if current in bundled:
                    with (historical/'targets'/f'{current}.rgb').open('rb') as f:
                        if hashlib.sha256(f.read(training)).hexdigest()!=bundled[current]:
                            raise ValueError(f'Committed E28 train pixels do not match the local E28 HDR: {current}')
                a['reused_e28'] = aid
                matched[a['id']] = dict(arm_id=aid, result_sha256=hashlib.sha256(z.read(name)).hexdigest(), target_id=current,
                                        in_committed_train_archive=current in bundled, cameras=r['cameras'])
                break
    return matched


def prepare(args):
    project=args.project.resolve(); out=args.output.resolve(); historical=args.e28.resolve()
    if ROOT.resolve() not in project.parents or project == (ROOT/'Light').resolve() or not (project/'ProjectSettings/ProjectVersion.txt').exists():
        raise ValueError('Use the isolated Unity project within this workspace.')
    if (not args.plan or args.sync) and (project/'Temp/UnityLockfile').exists():
        raise ValueError('The isolated Unity project is already in use.')
    if args.sync:
        shutil.copytree(ROOT/'Light/Assets/LightingMvp',project/'Assets/LightingMvp',dirs_exist_ok=True)
    source=project_manifest(project)
    source['Assets/Scenes/UrpNativeRoom.unity']=sha(project/'Assets/Scenes/UrpNativeRoom.unity')
    pinned=archived(26,'frozen-inputs.json')['asset_settings']
    if diff:=[k for k in pinned if pinned[k]!=source.get(k)]: raise ValueError(f'Isolated assets changed: {diff}')
    cases=build_inputs(source,historical); arms=matrix(cases)
    out.mkdir(parents=True,exist_ok=True); targets=out/'targets'; targets.mkdir(exist_ok=True)
    for c in cases.values():
        key=c['e28Target']; p=historical/'targets'/f'{key}.json'; a=targets/f'{key}.json'; rgb=a.with_suffix('.rgb')
        if p.is_file() and not a.exists():
            receipt=read(p)
            if sha(p.with_suffix('.rgb'))!=receipt['framesSha256']: raise ValueError(f'E28 HDR changed: {key}')
            shutil.copyfile(p.with_suffix('.rgb'),rgb); shutil.copyfile(p,a)
        if a.exists():
            receipt=read(a)
            if rgb.stat().st_size != (3*448*256+5*896*512)*12: raise ValueError(f'Unexpected frame layout: {key}')
            c.update(target_sha256=receipt['hash'], frames_sha256=receipt['framesSha256'], scale=receipt['scale'])
        if 'initial' in c: c['initial_sha256']=digest(c['initial']); c['truth_sha256']=digest(c['truth'])
    return project,out,source,cases,arms


def archive_revision_source(out, manifest, project):
    """Record the exact executable source, separate from assets already in Git."""
    rev=manifest['revision']; out.mkdir(parents=True,exist_ok=True)
    dst=out/f'native-source-{rev}.zip'
    expected={k:v for k,v in manifest['source'].items() if k.startswith('Assets/LightingMvp/') and not k.endswith('.meta')}
    if digest(expected)!=manifest['code'] or any(sha(project/p)!=h for p,h in expected.items()):
        raise ValueError(f'Native source does not match {rev} manifest')
    if dst.is_file():
        with zipfile.ZipFile(dst) as z:
            found={p:hashlib.sha256(z.read(p)).hexdigest() for p in z.namelist()}
        if found!=expected: raise ValueError(f'Native source archive changed for {rev}')
        return
    part=dst.with_suffix('.pending')
    with zipfile.ZipFile(part,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(expected): z.write(project/p,p)
    part.replace(dst)


def run(args):
    if not args.revision.isalnum(): raise ValueError('Revision must be alphanumeric.')
    project,out,source,cases,arms=prepare(args)
    targets=out/'targets'; inputs=references(out,source)
    reuse=reuse_e28(cases,arms,args.e28.resolve())
    code=digest({k:v for k,v in source.items() if k.startswith('Assets/LightingMvp') and not k.endswith('.meta')})
    versions={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('blackbox_e29*.py'))}
    def record(name,data):
        p=out/name
        if p.exists() and digest(read(p))!=digest(data): raise ValueError(f'{p.name} changed: use a documented new revision.')
        if not p.exists(): dump(p,data)
    manifest=dict(baseline=BASE,revision=args.revision,reason=args.reason,code=code,python=versions,source=source,
        cases={n:{k:v for k,v in c.items() if k not in ('initial','truth') and
                  (c['origin']=='E28' or k not in ('target_sha256','frames_sha256','scale'))} for n,c in cases.items()},arms=arms,e28_reuse=reuse,
        environment=dict(os=platform.platform(),machine=platform.machine(),system_gpu=next((read(p)['gpu'] for p in sorted(targets.glob('*.json'))),None)),views={'train':[448,256,3],'retake':[896,512,3],'held':[896,512,2]},
        quality={'strict':[.005,.005],'practical':[.02,.01],'improved':.0001},
        thresholds={'cm':5,'relative_intensity':.05,'mired':10,'uv':.05,'spot_degrees':3},
        checkpoint_boundaries=['full-FD model boundary','CMA handoff'])
    record(f'manifest-{args.revision}.json',manifest)
    if not args.plan:
        archive_revision_source(out, manifest, project)
    if args.plan: print(f'{len(arms)} rows registered; {sum(not a["gate"] for a in arms)} required.',flush=True);return
    known={a['id'] for a in arms}
    if args.only and set(args.only)-known: raise ValueError('Unknown requested arm.')
    if args.rerun:
        if not args.only or args.revision=='r1' or args.reason=='E29 initial preregistration.':
            raise ValueError('Reruns require --only, a new revision and an explicit reason.')
        if set(args.only)&set(reuse): raise ValueError('Committed E28 receipts are immutable.')
        store=(out/'superseded'/args.revision).resolve(); parent=(out/'arms').resolve()
        if store.parent!=(out/'superseded').resolve() or out not in store.parents or store.exists():
            raise ValueError('Invalid or existing rerun archive.')
        store.mkdir(parents=True); dump(store/'revision.json',dict(revision=args.revision,reason=args.reason,arms=args.only))
        for ident in args.only:
            src=(parent/ident).resolve(); dst=(store/ident).resolve()
            if src.parent!=parent or dst.parent!=store or src==dst: raise ValueError('Rerun path escapes evidence store.')
            if src.exists(): src.rename(dst)
    def launch(kind,tag,job):
        p=out/f'job-{tag}.json'; log=out/f'unity-{tag}.log'
        for file in (p,log):
            if file.exists(): file.rename(file.with_suffix(f'.{file.stat().st_mtime_ns}{file.suffix}'))
        dump(p,job)
        cmd=[str(args.unity.resolve()),'-batchmode','-force-d3d11','-job-worker-count','4','-projectPath',str(project),'-executeMethod',
             'LightingMvp.Editor.NativeRecoveryExperiment.BatchRun','-bbCase',kind,'-bbOutput',str(out),'-bbE27Job',str(p),
             '-bbE25Inputs',str(inputs),'-bbE28Targets',str(targets),'-bbE20Branch','blackbox','-bbE20BaseCommit',BASE,'-logFile',str(log)]
        proc=subprocess.run(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode: raise RuntimeError(f'Unity exit {proc.returncode}: {log}')
    def result(aid):
        if aid in reuse:
            with zipfile.ZipFile(E28/'raw-parameters.zip') as z:
                return json.loads(z.read(f'arms/{reuse[aid]["arm_id"]}/result.json'))
        p=out/'arms'/aid/'result.json'
        return read(p) if p.is_file() else None
    by_id={a['id']:a for a in arms}
    print(f'{len(reuse)} exact E28 baselines reused; {sum(bool(a.get("reuse")) for a in arms)} intra-study aliases.',flush=True)
    def resolved(a): return a.get('reuse',a['id'])
    stages=args.stages or ['R-target','R','A','A-snapshot','C-ladder','C-oracle','C-off','C-cone','B-baseline','B','C-Gram','D','E','F','F-gauge',
                           'G-parity','G-runtime','G-checkpoint','A-extension','B-plane','C-ratio','C-extension','D-transport','E-cdf']
    if set(stages)-{a['stage'] for a in arms}: raise ValueError('Unknown stage.')
    for stage in stages:
        gated=any(a['gate'] for a in arms if a['stage']==stage)
        gates=decide(out,arms,result) if gated else {}
        chosen=[a for a in arms if a['stage']==stage and (not a['gate'] or (gates[a['gate']]['ready'] and a['case'] in gates[a['gate']]['selected']))
                and not a.get('reuse') and not a.get('pending')
                and (not args.only or a['id'] in args.only) and result(a['id']) is None]
        if not chosen: continue
        need={a['case']:cases[a['case']].copy() for a in chosen}
        for c in need.values():
            if dep:=c.get('snapshot_of'):
                prior=result(resolved(by_id[dep]))
                if not prior or prior['status']!='completed' or not prior.get('final'):
                    raise ValueError(f'Complete {dep} before {stage}:{c["id"]}.')
                c.update(initial=prior['final'],initial_sha256=digest(prior['final']),historical_cameras=prior['cameras'],historical_stop=prior['stop'])
        new={c['e28Target']:c for c in need.values() if not (targets/f'{c["e28Target"]}.json').exists()}
        tag=f'{args.revision}-{stage}'
        if new: launch('e28-capture',tag+'-capture',dict(cases=list(new.values()),arms=[],source_sha256=code))
        sampled=[]
        for c in need.values():
            if c.get('e28Fixture'):
                f=read(targets/'fixtures'/c['id']/'fixture.json')
                if f.get('e28Failure'):
                    for a in chosen:
                        if a['case']!=c['id']: continue
                        d=out/'arms'/a['id']; d.mkdir(parents=True,exist_ok=True)
                        dump(d/'result.json',dict(id=a['id'],status='sampling_failed',reason=f['e28Failure']))
                    sampled.append(c['id']); continue
                c.update(initial=f['initial'],truth=f['truth'],initial_sha256=digest(f['initial']),truth_sha256=digest(f['truth']))
            t=read(targets/f'{c["e28Target"]}.json');c.update(target_sha256=t['hash'],frames_sha256=t['framesSha256'],scale=t['scale'])
        chosen=[a for a in chosen if a['case'] not in sampled]
        for a in chosen:
            c=need[a['case']]; a.update(target_sha256=c['target_sha256'],frames_sha256=c['frames_sha256'],initial_sha256=c['initial_sha256'],truth_sha256=c['truth_sha256'])
        freeze=dict(cases=list(need.values()),arms=chosen,source_sha256=code)
        record(f'frozen-{tag}-{digest([a["id"] for a in chosen])[:12]}.json',freeze)
        print(f'{stage}: running {len(chosen)} arms',flush=True)
        cold=[a for a in chosen if stage!='G-checkpoint' or not (out/'arms'/a['id']/'checkpoint-v2.state').exists()]
        if cold: launch('e27-run',tag,dict(freeze,arms=cold))
        if stage=='G-checkpoint':
            resume=[dict(a,e29Resume=True) for a in chosen if (out/'arms'/a['id']/'checkpoint-v2.state').is_file() and result(a['id']) is None]
            if resume: launch('e27-run',tag+'-restart',dict(freeze,arms=resume))
        received=[result(a['id']) for a in chosen]
        done=[r for r in received if r and (r['status']=='completed' or stage=='G-parity' and r.get('stop') in ('spot_api_and_jacobian','fixed_gpu_parity'))]
        suffix='' if stage in ('R-target','B','C-Gram','G-parity','F-gauge') else f', recovered {sum(bool(r.get("pass")) for r in done)}'
        print(f'{stage}: completed {len(done)}/{len(chosen)}'+suffix,flush=True)
    dump(out/'gates.json',decide(out,arms,result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=PROJECT);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--e28',type=Path,default=ROOT/'tmp/e28-main');p.add_argument('--unity',type=Path,default=Path(r'E:\UnityEngine\2022.3.62f3c1\Editor\Unity.exe'))
    p.add_argument('--stages',nargs='+');p.add_argument('--only',nargs='+');p.add_argument('--sync',action='store_true');p.add_argument('--plan',action='store_true')
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--revision',default='r1');p.add_argument('--reason',default='E29 initial preregistration.')
    run(p.parse_args())


if __name__=='__main__': main()
