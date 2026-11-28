"""Freeze and execute E28 on the isolated URP batch project. No writes to the main editor."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from blackbox_e24 import ROOT, manifest as project_manifest
from blackbox_e25 import references
from blackbox_e26 import digest, dump, read
from blackbox_e27 import PUBLISH as E27, archived, cases as older_cases, SEEDS

BASE = 'd73e7570736d952d99d69b293528444d25bc5da6'
PUBLISH = ROOT / 'docs/blackbox-e28'
STARTS = ('L6-I', 'WF35', 'new-4211', 'color-full-4211-xyziuv', 'C13', 'C16', 'OK20', 'W35-2003', 'color-full-911-xyziuv')
HARD = STARTS[:6]
GOOD = STARTS[6:]
SNAPSHOTS = ('WF35-S', 'new-4211-S', 'color-full-4211-xyziuv-S', 'C13-S', 'C16-S', 'L6-S')
SPOTS = ('S1', 'S2', 'S3-W', 'S3-C')


def history():
    defs = older_cases()
    snaps = {
        'WF35-S': 'A1-WF35-S-fd20-C3-4725', 'new-4211-S': 'transfer-new-4211-X0-C3-4725',
        'color-full-4211-xyziuv-S': 'D2-color-full-4211-xyziuv-baseline-C3-4725',
        'C13-S': 'A1-C13-S-fd20-C3-4725', 'C16-S': 'A1-C16-S-fd20-C3-4725',
        'L6-S': 'A1-L6-S-fd20-Off-4725', 'L6-hist-S': 'C-L6-S-hist16-Off-4725',
    }
    original = {
        'L6-I': 'A2-L6-I-A0-Off-4725', 'C13': 'B2-C13-X0-C3-4725', 'C16': 'A2-C16-A0-C3-4725',
        'OK20': '0-OK20-baseline-C3-4725', 'W35-2003': 'E-W35-2003-GPU-1-C3-4725',
        'WF35': 'B2-WF35-X0-C3-4725', 'CF-O': 'B2-CF-O-X0-Off-4725',
        'new-4211': 'transfer-new-4211-X0-C3-4725',
        **{f'color-full-{s}-xyziuv': f'D2-color-full-{s}-xyziuv-baseline-C3-4725' for s in (4211,509,911)},
    }
    def rows(archive, key, aid, use_final=False):
        path = f'arms/{aid}/result.json'; r = json.loads(archive.read(path))
        scene, target, mode, axes = r['config'].split(':')
        initial = r['final' if use_final else 'initial']
        assert initial and r['truth']
        return dict(id=key, scene=scene, target=target, mode=mode, axes=axes, active=[5] if key.startswith('L6') else list(range(7)),
                    truth=r['truth'], initial=initial, historical_target_sha256=r['targetSha256'], historical_arm=aid,
                    historical_pass=r['pass'], historical_cameras=r['cameras'], historical_member=path,
                    historical_cost_kind='archived_increment' if key=='L6-hist-S' else 'archived_trace')
    def equal(a,b): return len(a)==len(b) and all(abs(x-y)<1e-12 for x,y in zip(a,b))
    out = {}
    with zipfile.ZipFile(E27 / 'raw-parameters.zip') as z:
        for key, aid in original.items():
            out[key]=rows(z,key,aid)
            if key in defs and (not equal(out[key]['initial'],defs[key]['initial']) or not equal(out[key]['truth'],defs[key]['truth'])):
                raise ValueError(f'E27 historical snapshot differs: {key}')
        for key, aid in snaps.items():
            out[key]=rows(z,key,aid,key in ('new-4211-S','color-full-4211-xyziuv-S','L6-hist-S'))
        for key, previous in [('L6-S','L6-I'),('WF35-S','WF35'),('C13-S','C13'),('C16-S','C16')]:
            # The stored E25/26 checkpoint is not the E27 rerun terminal state.
            out[key]['historical_cost_kind']='earlier_round_snapshot'
            if key=='WF35-S':
                rr=next(r for r in archived(26,'e26-d-joint-complex-509/color-snapshots.json')['samples'] if r['method']=='C3' and '35D' in r['arm'])
                out[key]['historical_cameras']=rr['cameras'];out[key]['historical_cost_kind']='E26_optimization_cameras'
            else:
                name='a-views-classroom' if key=='L6-S' else 'c-classroom-'+('1301' if key=='C13-S' else '1601')
                rr=next(r for r in archived(25,name+'/summary.json')['arms'] if ('_V3_' in r['id'] if key=='L6-S' else r['method']=='C3'))
                out[key]['historical_cameras']=3*rr['evaluations'];out[key]['historical_cost_kind']='E25_three_views_times_archived_evaluations'
            assert equal(out[key]['initial'],defs[key]['initial']) and equal(out[key]['truth'],out[previous]['truth'])
    return out


def matrix():
    cases=history(); arms=[]
    def put(stage, key, label, policy='base', seed=0, budget=4725, method=None, gate='', save=False, **options):
        method=method or ('Off' if cases[key]['target']=='Off' else 'C3')
        aid=f'{stage}-{key}-{label}' + (f'-s{seed}' if seed else '')
        arms.append(dict(id=aid,stage=stage,case=key,label=label,policy='e28-'+policy,seed=seed,cap=budget,method=method,
                         gate=gate,mandatory=not bool(gate), e28=True,e28Save=save,
                         gpu=options.pop('gpu',method=='C3' and cases[key].get('e28Transform')!='display'),**options))
    for key in (*STARTS,'CF-O','color-full-509-xyziuv'):
        put('R', key,'B0', save=key in ('OK20','C13'))
    for key in ('L6-I','L6-S'): put('R',key,'legacy-branch','legacy-branch',direct=key.endswith('-S'),save=True)
    for key in ('WF35','new-4211'):
        for seed in SEEDS: put('R',key,'B1','x1',seed=seed,save=seed==1701)
    for key in ('CF-O',):
        for seed in SEEDS: put('C',key,'C0','cma',seed=seed,e28Fraction=100)
    for key in SNAPSHOTS:
        put('A1',key,'A0','continuation', blocked='E27 archived theta but not the live LM damping/trust state; true continuation is not recoverable.')
        put('A1',key,'A1')
        for label,policy in [('A2','coord'),('A3','orth'),('A4','full'),('A5','gram')]:
            for seed in SEEDS if policy in ('orth','full') else (0,):
                put('A1',key,label,policy,seed=seed,save=key in SNAPSHOTS[:3] and (seed in (0,1701)))
    for key in SNAPSHOTS[:4]:
        for pol in ('K1','K3','KR'):
            for seed in (0,*SEEDS) if pol!='KR' else (0,):
                put('A2',key,pol,pol.lower(),seed=seed,gate=('pool-seed' if pol!='KR' else ''),
                    planned_required=pol!='KR')
    for key in STARTS:
        if key not in ('WF35','new-4211'):
            for seed in SEEDS: put('B',key,'B1','x1',seed=seed)
        put('B',key,'B3','branch',branch_models=3)
        for label,policy in [('B2','poll'),('B4','hybrid')]+([('B5','h1-first')] if key in ('C13','C16') else []):
            for seed in (0,*SEEDS): put('B',key,label,policy,seed=seed,gate='pool-seed',planned_required=True)
    for key in ('L6-I','L6-S','WF35'): put('B',key,'B3-8','branch',branch_models=8)
    for key in ('C13','color-full-4211-xyziuv'): put('B2',key,'B3-pairs','double-view',gate='single-no-benefit',branch_models=3)
    for n,f in enumerate((40,70,90),1):
        for seed in SEEDS: put('C','CF-O',f'C{n}','cma',seed=seed,e28Fraction=f,save=n==2 and seed==1701)
    put('C','CF-O','C0-double','cma',seed=1701,e28Fraction=100,budget=9450,gate='cma-tail')
    put('C','L6-S','H0'); put('C','L6-S','view','branch',branch_models=3)
    for i,(w,b,m) in enumerate(((16,16,0),(32,16,0),(16,32,0),(32,32,0),(16,16,50),(32,16,50)),1):
        put('C','L6-S',f'H{i}','cdf',e28Window=w,e28Bins=b,e28Fraction=m)
    put('C','L6-hist-S','RGB-from-E27')

    def fixture(key,scene,level,active,spots=(),colors='original',gt=101,seed=32,distance=.2,angle=10,power=.2,col=0,
                overlap=0, target='Hard', kind='spot', transform=''):
        a=['']*7; cc=[colors]*7 if isinstance(colors,str) else list(colors)
        for lamp in active:
            a[lamp]='ab' if level=='S1' else 'xyzi'+('ab' if lamp in spots and level not in ('fixed','control') else '')
            if level!='S1': a[lamp]+=dict(original='',white='t',colored='uv')[cc[lamp]]
            if lamp in spots and level in ('outer','cones'): a[lamp]+='o'+('n' if level=='cones' else '')
        cases[key]=dict(id=key,scene=scene,mode=colors if isinstance(colors,str) else 'mixed',target=target,
                        active=list(active), axes=next(a[l] for l in active) if not spots else 'layout',e28Axes=a,e28Colors=cc,
                        e28Spots=list(spots),e28Fixture=kind,e28GtSeed=gt,e28InputSeed=seed,e28Distance=distance,e28PerturbDegrees=angle,
                        e28IntensityStep=power,e28ColorStep=col,e28Overlap=overlap,e28Transform=transform,level=level)

    for scene in ('room','complex'):
        for lamp in (1,4):
            for s,noise in enumerate((10,25)):
                for level in SPOTS:
                    key=f'{scene}-{level}-L{lamp+1}-p{s+1}'; mode={'S3-W':'white','S3-C':'colored'}.get(level,'original')
                    fixture(key,scene,level,[lamp],[lamp],mode,gt=343+lamp,seed=619+s,distance=0 if level=='S1' else (.2,.3)[s],angle=noise,
                            power=0 if level=='S1' else (.2,.35)[s],col=(20,40)[s] if mode=='white' else (.3,.6)[s],overlap=0 if lamp==1 else 2)
                    for name,method,a in [('H1','H1',False),('C3-H','C3',False)]+([('C3-A','C3',True)] if level!='S1' and s==0 else []):
                        put('D2',key,name,budget=1500,method=method,e28AnchorDirection=a,save=s==1 and scene=='complex' and name=='C3-H')
                    if scene=='complex' and level!='S1' and s==1:
                        put('D2X',key,'C3-A',budget=1500,e28AnchorDirection=True,gate='anchored-selected',save=True)
                    if level=='S2':
                        control=key+'-fixed'; fixture(control,scene,'fixed',[lamp],[lamp],gt=343+lamp,seed=619+s,distance=(.2,.3)[s],angle=0,
                              power=(.2,.35)[s],overlap=0 if lamp==1 else 2)
                        put('D2',control,'fixed-axis',budget=1500)
                        if s==0:
                            pt=key+'-point'; fixture(pt,scene,'fixed',[lamp],gt=343+lamp,seed=619+s,distance=.2,angle=0,power=.2,overlap=0 if lamp==1 else 2)
                            put('D2',pt,'point-context-not-paired',budget=1500)
                    if level in ('S2','S3-C') and s==0: put('D1',key,'numerics','spot-audit',budget=1500)
                    if level=='S3-W' and s==0: put('D1W',key,'white-spectrum','spot-audit',budget=1500)
    for config,mode,n in [('double','original',4),('double-W','white',2),('double-C','colored',2),('mix','original',2),
                           ('mix-W','white',2),('mix-C','colored',2),('mix-split',['original','white','colored','white','colored','original','white'],2)]:
        for j in range(n):
            key=f'complex-{config}-p{j+1}'; spots=[1,4] if config.startswith('double') else [1,3,4];
            fixture(key,'complex',config,spots if config.startswith('double') else range(7),spots,mode,gt=777,seed=970+j,
                    distance=(.2,.3)[j%2],angle=(10,25)[j%2],power=(.2,.35)[j%2],col=30 if mode=='white' else .3,
                    overlap=2 if j>=2 or j==1 and n==2 else 0)
            gate=f'advance-{config}'
            put('D3',key,'C3',gate=gate,save=True)
            for seed in (0,*SEEDS): put('D3',key,'adaptive','pending',seed=seed,gate=gate)
            if config.startswith('mix') and j==1:
                put('D3',key,'C3-double',budget=9450,gate=gate)
    for level in ('outer','cones'):
        for s,lamp in enumerate((1,4)):
            key=f'complex-{level}-L{lamp+1}'; fixture(key,'complex',level,[lamp],[lamp],gt=343+lamp,seed=619+s,distance=.2,overlap=0 if s==0 else 2)
            ctl=f'{key}-control'; cases[ctl]=dict(cases[key],id=ctl,e28Axes=[a.replace('o','').replace('n','') for a in cases[key]['e28Axes']])
            for lab,pol,anchor in [('hard','base',False),('anchor','base',True),('audit','spot-audit',False)]:
                put('D4',key,lab,pol,budget=1500,gate='advance-cones' if level=='cones' else 'advance-outer',e28AnchorDirection=False,e28AnchorCones=anchor)
            put('D4',ctl,'fixed-cones',budget=1500,gate='advance-cones' if level=='cones' else 'advance-outer')
            if level=='outer':
                iso=f'{key}-isolated'; cases[iso]=dict(cases[key],id=iso,level='outer-isolated',e28Axes=['o' if k==lamp else '' for k in range(7)],
                    e28Distance=0,e28PerturbDegrees=0,e28IntensityStep=0)
                put('D4',iso,'outer-only-hard',budget=1500,gate='advance-outer')
                put('D4',iso,'outer-only-anchored',budget=1500,gate='advance-outer',e28AnchorCones=True)
    for scene,gt in [('complex',77301),('classroom',88301),('room',99301)]:
        for index,(mode,distance) in enumerate(zip(('original','white','colored'),(.2,.3,.6))):
            key=f'{scene}-GT-P{28+7*index}'; fixture(key,scene,'Point',range(7),colors=mode,gt=gt,seed=317+index,kind='independent',distance=distance,
                    power=(.2,.35,.35)[index],col=35 if mode=='white' else .5,overlap=(index+(scene=='classroom'))%2)
            put('E1',key,'C3',save=True)
            for seed in (0,*SEEDS): put('E1',key,'adaptive','pending',seed=seed,gate='policy-seed',planned_required=True)
        for j in range(2):
            key=f'{scene}-GT-mix-p{j+1}'; fixture(key,scene,'mixed',range(7),[1,3,4],('original','colored')[j],gt=gt,seed=318+j,kind='independent',
                    distance=(.3,.6)[j],angle=(10,25)[j],power=.35,col=.5,overlap=j)
            put('E1',key,'C3',gate='advance-E-mixed',save=True)
            for seed in (0,*SEEDS): put('E1',key,'adaptive','pending',seed=seed,gate='advance-E-mixed')
    for src in ('complex-GT-P28','room-GT-P35'):
        for transform in (('ev+0.5' if src.startswith('complex') else 'ev-0.5'),'wb','display'):
            key=src+'-'+transform; cases[key]=dict(cases[src],id=key,e28Transform=transform)
            put('E2',key,'C3',save=True)
            for seed in (0,*SEEDS): put('E2',key,'adaptive','pending',seed=seed,gate='policy-seed',planned_required=True)
    put('F','OK20','parity','parity')
    for key in GOOD:
        for j in range(1,2 if key=='W35-2003' else 4):
            for gpu in (False,True): put('F',key,f'{"GPU" if gpu else "CPU"}-{j}','timed',gpu=gpu,repeat=j)
    for group in ('spot','mix'):
        pool = [key for key in cases if key.startswith('complex-S2') and '-fixed' not in key and '-point' not in key] if group=='spot' else [k for k in cases if k.startswith('complex-mix-') and not k.startswith('complex-mix-GT')]
        for key in pool:
            for j in range(1,2 if group=='spot' else 4):
                for gpu in (False,True):
                    label=('GPU' if gpu else 'CPU')+(f'-{j}' if group=='mix' else '')
                    put('F',key,label,'timed',gpu=gpu,repeat=j,gate=f'profile-selected-{group}',budget=1500 if group=='spot' else 4725)
    if len({a['id'] for a in arms})!=len(arms): raise ValueError('Duplicate E28 arm ID.')
    return cases,arms


def receipt(output,a):
    p=output/'arms'/a['id']/'result.json'
    return read(p) if p.is_file() else None


def passed(r):
    return r and r['status']=='completed' and r['pass']


def completed(r):
    return r and r['status']=='completed'


def csv_rows(p):
    if p.is_file():
        with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    return []


def choose(output, plan):
    arms=plan['arms']; cases={c['id']:c for c in plan['cases']}; r={a['id']:receipt(output,a) for a in arms}
    def cohort(stage,labels,keys=()): return [a for a in arms if a['stage']==stage and a['label'] in labels and (not keys or a['case'] in keys)]
    pf=[]; pool=None; audit_ok=None; mode=None; policy=None
    pco=cohort('A1',('A1','A2','A3','A4','A5'))
    if all(r[a['id']] for a in pco):
        for label,code in [('A2','coord'),('A3','orth'),('A4','full'),('A5','gram')]:
            aa=[a for a in pco if a['label']==label]; ok=[a for a in aa if completed(r[a['id']])];
            groups={k:[a for a in ok if a['case']==k] for k in SNAPSHOTS}
            rate=sum(sum(bool(passed(r[a['id']])) for a in group)/max(1,len(group)) for group in groups.values());
            key_rate=sum(sum(bool(passed(r[a['id']])) for a in groups[k])/max(1,len(groups[k])) for k in SNAPSHOTS[:2]);
            f=sum(sum(r[a['id']]['loss']/max(1e-15,r[a['id']]['initialLoss']) for a in g)/max(1,len(g)) if g else 1 for g in groups.values());
            cost=sum(r[a['id']]['cameras'] for a in ok)/max(1,len(ok)); pf.append(dict(label=label,pool=code,rate=rate,key_rate=key_rate,normalized_loss=f,cost=cost,completed=len(ok)))
        pool=max(pf,key=lambda a:(a['key_rate'],a['rate'],-a['normalized_loss'],-a['cost']))['pool']
    da=cohort('D1',('numerics',),[k for k,c in cases.items() if c['scene']=='complex'])+cohort('D1W',('white-spectrum',),[k for k,c in cases.items() if c['scene']=='complex']); d2=cohort('D2',('C3-H','C3-A'),[k for k,c in cases.items() if c['scene']=='complex']);
    dstats={}; gates={}; mode_counts={}
    audit_breakdown = {}
    if da and all(r[a['id']] for a in da):
        for a in da:
            folder=output/'arms'/a['id']
            api=csv_rows(folder/'spot-api.csv'); geometry=csv_rows(folder/'spot-chart-audit.csv');
            rows=csv_rows(folder/'spot-jacobian.csv')
            rank=[row for row in rows if row['model'] in ('hard','anchored') and row['fd_requested']=='1']
            audit_breakdown[a['id']]=dict(native_api=bool(api) and all(row['pass']=='1' for row in api),
                chart=all(row['pass']=='1' for row in geometry), full_rank=bool(rank) and all(int(row['rank'])==len(row['eigenvalues'].split(';')) for row in rank),
                gpu_parity=bool(passed(r[a['id']])))
        # D3's admission criterion is API/identifiability. Numeric CPU/GPU misses are tracked separately by F.
        audit_ok=all(x['native_api'] and x['chart'] and x['full_rank'] for x in audit_breakdown.values())
    if d2 and all(r[a['id']] for a in d2):
        for level in SPOTS[1:]:
            gr=[a for a in d2 if cases[a['case']]['level']==level]; common={a['case'] for a in gr if a['label']=='C3-A'}
            dstats[level]={lab:sum(bool(passed(r[a['id']])) for a in gr if a['label']==lab and (lab!='C3-H-paired' or a['case'] in common)) for lab in ('C3-H','C3-A')}
            dstats[level]['C3-H-paired']=sum(bool(passed(r[a['id']])) for a in gr if a['label']=='C3-H' and a['case'] in common)
        mode='anchored' if sum(x['C3-A'] for x in dstats.values())>sum(x['C3-H-paired'] for x in dstats.values()) else 'hard'
        for suffix,level in [('double','S2'),('double-W','S3-W'),('double-C','S3-C')]:
            label='C3-A' if mode=='anchored' else 'C3-H'
            required=[a for a in d2 if cases[a['case']]['level']==level and a['label']==label]
            if mode=='anchored': required+=cohort('D2X',(label,),[k for k,c in cases.items() if c.get('level')==level])
            ready=len(required)==4 and all(r[a['id']] for a in required)
            hits=sum(bool(passed(r[a['id']])) for a in required)
            mode_counts[level]=dict(model=mode,ready=ready,chosen_pass=hits,chosen_complete=sum(bool(completed(r[a['id']])) for a in required),chosen_cases=4)
            if audit_ok is not None and ready: gates['advance-'+suffix]=bool(audit_ok and hits>=3)
        if 'advance-double' in gates: gates['advance-outer']=gates['advance-double']
    # Apply the same admissions to each complete, frozen method. Do not combine wins from different methods.
    # r1/r3 checked C3 alone; retain those counts, and track the already-frozen B strategy independently.
    ladder_scores={}; mixed_admission={}
    def ladder_results(level, label):
        opts=cohort('D3',(label,),[k for k,c in cases.items() if c.get('level')==level]); blocks={}
        for a in opts:
            # The validated exploration family here is deterministic (coord/B4). If a future run uses
            # random directions, only the registered stochastic labels form the corresponding block.
            if label=='adaptive' and pool is None: return None
            if label=='adaptive' and bool(a['seed'])!=(pool in ('orth','full')): continue
            blocks.setdefault(a['case'],[]).append(r[a['id']])
        if not blocks or any(not case or not all(x is not None for x in case) for case in blocks.values()): return None
        return sum(sum(bool(passed(x)) for x in case)>len(case)/2 for case in blocks.values())
    for level in ('double','double-W','double-C','mix','mix-W','mix-C','mix-split'):
        ladder_scores[level]={label:ladder_results(level,label) for label in ('C3','adaptive')}
    for policy_name in ('C3','adaptive'):
        fixed=ladder_scores['double'][policy_name]
        allowed=None if fixed is None and gates.get('advance-double') is not False else fixed is not None and fixed>=3
        by_mode={'mix':allowed}
        for suffix in ('W','C'):
            value=ladder_scores['double-'+suffix][policy_name]
            by_mode['mix-'+suffix]=(False if allowed is False or gates.get('advance-double-'+suffix) is False
                 else None if allowed is None or value is None else value>=1)
        three=[by_mode[s] for s in ('mix','mix-W','mix-C')]
        by_mode['mix-split']=False if False in three else None if None in three else True
        mixed_admission[policy_name]=by_mode
    for mode_key in ('mix','mix-W','mix-C','mix-split'):
        flags=[entry[mode_key] for entry in mixed_admission.values()]
        if True in flags: gates['advance-'+mode_key]=True
        elif None not in flags: gates['advance-'+mode_key]=False
    independent_flags=[]
    for label in ('C3','adaptive'):
        flags=[mixed_admission[label][k] for k in ('mix','mix-C')]
        tests=[ladder_scores[k][label] for k in ('mix','mix-C')]
        independent_flags.append(False if False in flags else None if None in flags or None in tests else min(tests)>=1)
    if True in independent_flags: gates['advance-E-mixed']=True
    elif None not in independent_flags: gates['advance-E-mixed']=False
    if gates.get('advance-outer') is False: gates['advance-cones']=False
    else:
        rr=[r[a['id']] for a in cohort('D4',('outer-only-hard','outer-only-anchored','hard','anchor'),[k for k,c in cases.items() if c.get('level') in ('outer','outer-isolated')])]
        # The joint cone diagnosis follows the isolated outer-angle phase. Its recovery outcome gates
        # any future inclusion of cone parameters in a seven-light layout, not execution of the audit.
        if rr and all(rr): gates['advance-cones']=all(completed(x) for x in rr)
    bstats={}
    if pool:
        seeded=pool in ('orth','full'); entries=[a for a in cohort('B',('B2','B3','B4'),STARTS) if a['label']=='B3' or bool(a['seed'])==seeded]
        if entries and all(r[a['id']] for a in entries):
            ref={a['case']:r[a['id']] for a in cohort('R',('B0',),STARTS)}
            for label in ('B2','B3','B4'):
                b=[a for a in entries if a['label']==label]; comp=[r[a['id']] for a in b if completed(r[a['id']])];
                successful=[(ref[t['case']],t) for t in comp if t['case'] in GOOD and passed(ref[t['case']])];
                preserve=all(passed(t) and t['firstIncumbentCamera']<=1.1*p['firstIncumbentCamera'] for p,t in successful) and len(successful)==len([a for a in b if a['case'] in GOOD]);
                nr=[t['cameras']/max(1,p['cameras']) for p,t in successful]; nr.sort(); mid=nr[len(nr)//2] if nr else 999.
                counts={k:sum(bool(passed(t)) for t in comp if t['case']==k) for k in HARD};
                mean=sum(v/(len(SEEDS) if seeded and label!='B3' else 1) for v in counts.values());
                loss=sum(t['loss']/max(1e-12,t['initialLoss']) for t in comp)/max(1,len(comp));
                bstats[label]=dict(recovered_by_case=counts,recovered_average=mean,normalized_loss=loss,preserve_first=preserve,median_total_ratio=mid,complete=len(comp),planned=len(b))
            policy=max(bstats,key=lambda label:(bstats[label]['preserve_first'] and bstats[label]['median_total_ratio']<=1.15,bstats[label]['recovered_average'],-bstats[label]['normalized_loss']))
    proof=dict(pool=pool, pool_scores=pf, policy=policy, b_stats=bstats, direction=mode, spot_audit_pass=audit_ok, spot_audit_breakdown=audit_breakdown, spot_stats=dstats, spot_chosen_matched=mode_counts, spot_gates=gates, spot_ladder_scores=ladder_scores, spot_mixed_admission_by_method=mixed_admission)
    cpu_mix = [a for a in arms if a['gate']=='profile-selected-mix' and a['label'].startswith('CPU') and completed(r[a['id']])]
    ratios=[]
    for a in cpu_mix:
        pp=csv_rows(output/'arms'/a['id']/'profiling.csv')
        if pp and float(pp[0]['opt_wall_s'])>0:
            ratios.append(dict(arm=a['id'],fraction=float(pp[0]['gram_gradient_s'])/float(pp[0]['opt_wall_s'])))
    proof['gpu_gram_gate']=dict(stable_threshold=.2,repeats=ratios,launch=(len(ratios)>=3 and all(x['fraction']>=.2 for x in ratios)),
                                reason='at least three hot CPU runs of a passing high-dimensional mixed case with Gram share at least 20%')
    decisions={}
    for a in arms:
        gate=a['gate']; selected=None; effective=dict(a); launch=True; reason='mandatory'
        def eligible_seed(random_): return bool(a['seed'])==random_
        if a.get('blocked'): launch=False; reason=a['blocked']
        elif gate=='pool-seed': launch=None if pool is None else eligible_seed(pool in ('orth','full'));selected=pool;reason='A1 paired pool and seed rule'
        elif gate=='policy-seed': launch=None if not policy else eligible_seed(policy!='B3' and pool in ('orth','full'));reason='frozen B policy and seed rule'
        elif gate=='anchored-selected': launch=None if not mode else mode=='anchored';reason='Selected direction model must be validated on all four matched Complex starts.'
        elif gate=='single-no-benefit':
            b=r.get(f"B-{a['case']}-B3"); launch=None if not b else completed(b) and not b['explored'];reason='single-view branch did not improve'
        elif gate=='cma-tail':
            b=r.get('C-CF-O-C0-s1701'); launch=None
            if completed(b):
                gens=csv_rows(output/'arms'/b['id']/'cma-trials.csv');launch=len(gens)>12 and float(gens[-1]['incumbent_f'])<.99*float(gens[-12]['incumbent_f'])
            reason='>1% improvement over final 12 generations for declared seed'
        elif gate.startswith('profile-selected-'):
            group=gate.split('-')[-1]; opts=[t for t in arms if t['gate']==gate and t['label'] in ('CPU','CPU-1')];
            def referenced(t):
                k=t['case']
                if group=='mix': return r.get('D3-'+k+'-C3')
                if mode=='anchored': return r.get('D2-'+k+'-C3-A') or r.get('D2X-'+k+'-C3-A')
                return r.get('D2-'+k+'-C3-H')
            options=[(t,referenced(t)) for t in opts]
            good=[t['case'] for t,x in options if passed(x)]
            if good:
                chosen=min(good,key=lambda k:(-sum(map(len,cases[k]['e28Axes'])),k))
                launch=a['case']==chosen
            elif group=='mix':
                mix_labels=('mix','mix-W','mix-C','mix-split')
                resolved=all(gates.get('advance-'+k) is not None for k in mix_labels)
                launch=False if resolved and all(gates.get('advance-'+cases[t['case']]['level']) is False or x for t,x in options) else None
            else: launch=False if options and all(x for _,x in options) else None
            reason='highest-dimension available passing fixed input; lexicographic tie-break'
        elif gate:
            launch=gates.get(gate);reason='paired Spot stage gates';
            if launch and a['policy']=='e28-pending': launch=None if not policy else eligible_seed(policy!='B3' and pool in ('orth','full'))
        if a['policy']=='e28-pending' and policy:
            effective['policy']='e28-'+{'B2':'poll','B3':'branch','B4':'hybrid'}[policy]; selected=pool
        if a['stage'] in ('D3','D4','F','E1') and cases[a['case']].get('e28Spots'): effective['e28AnchorDirection']=mode=='anchored'
        effective['selected']=selected or ''
        decisions[a['id']]=dict(launch=launch,reason=reason,selected=selected,effective=effective)
    return decisions,proof


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=ROOT/'tmp/e24-work/project');p.add_argument('--unity',type=Path,default=Path(r'E:\UnityEngine\2022.3.62f3c1\Editor\Unity.exe'))
    p.add_argument('--output',type=Path,default=ROOT/'tmp/e28');p.add_argument('--sync',action='store_true');p.add_argument('--stages',nargs='+');p.add_argument('--only',nargs='+');p.add_argument('--plan',action='store_true')
    p.add_argument('--revision',default='r1');p.add_argument('--revision-reason',default='Initial preregistration.');p.add_argument('--replay',action='store_true')
    p.add_argument('--report',type=Path);p.add_argument('--verify',type=Path)
    args=p.parse_args()
    if args.verify:
        from blackbox_e28_report import verify
        try: verify(args.verify)
        except ValueError as e: p.exit(1, str(e)+"\n")
        return
    if args.report:
        from blackbox_e28_report import export
        export(args.output,args.report);return
    project=args.project.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if project==ROOT/'Light' or ROOT.resolve() not in project.parents or not (project/'ProjectSettings/ProjectVersion.txt').is_file():
        raise ValueError('An existing isolated project under the workspace is required.')
    if not args.revision.isalnum(): raise ValueError('Revision must be alphanumeric.')
    if args.replay and (not args.only or args.revision=='r1'): raise ValueError('Explicit new revision and exact --only IDs required for rerun.')
    if args.sync:
        shutil.copytree(ROOT/'Light/Assets/LightingMvp',project/'Assets/LightingMvp',dirs_exist_ok=True)
    source=project_manifest(project); pinned=archived(26,'frozen-inputs.json')['asset_settings']; changes=[k for k in pinned if pinned[k]!=source.get(k)]
    if changes: raise ValueError(f'Frozen historical rendering assets differ: {changes}')
    inputs=references(out,source); source['Assets/Scenes/UrpNativeRoom.unity']=hashlib.sha256((project/'Assets/Scenes/UrpNativeRoom.unity').read_bytes()).hexdigest()
    scene_map={'classroom':source['Assets/ClassroomScale/room.bytes'],'room':source['Assets/Scenes/UrpNativeRoom.unity'],'complex':source['Assets/Scenes/UrpNativeComplexRoom.unity']}
    asset_hash=digest({k:v for k,v in source.items() if not k.startswith('Assets/LightingMvp')}); code=digest({k:v for k,v in source.items() if not k.endswith('.cs.meta')});
    cases,arms=matrix()
    for c in cases.values():
        c['scene_sha256']=scene_map[c['scene']]; keys=('scene','target','mode','truth','e28Transform','e28Spots','e28Colors','e28GtSeed','e28Overlap','e28Fixture');
        # Input seed/tier never affects the target's identity; direction and color generation uses the GT recipe only.
        c['e28Target']=digest([asset_hash,{k:c.get(k) for k in keys}]);
    for a in arms:
        c=cases[a['case']];a['target_recipe_sha256']=c['e28Target'];a['scene_sha256']=c['scene_sha256']; a['code_version']=code
        a['active_axes']=c.get('e28Axes') or [c['axes']]*len(c['active'])
        a['initial_sha256']=digest(c['initial']) if 'initial' in c else None
    study=dict(baseline=BASE, assets={k:v for k,v in source.items() if not k.startswith('Assets/LightingMvp')},source_sha256=code,
               code_files=source,revision=args.revision,revision_reason=args.revision_reason,
               budgets=dict(standard=4725,diagnostic=9450,spot_single=1500,exploration_fraction=.4),
               thresholds=dict(cm=5,intensity=.05,mired=10,uv=.05,direction_deg=3,outer_deg=3,inner_deg=3),
               views=dict(train=[448,256,3],retake=[896,512,3],held=[896,512,2]),
               cases=list(cases.values()),arms=arms)
    manifest=out/('experiment-manifest.json' if args.revision=='r1' else 'experiment-manifest-'+args.revision+'.json')
    if manifest.exists() and digest(read(manifest))!=digest(study): raise ValueError('Manifest identity changed; use a new --revision with reason.')
    if not manifest.exists(): dump(manifest,study)
    if args.plan: print(f'{len(arms)} registered rows including gated and alternate seeds');return
    if args.only and (set(args.only)-{a['id'] for a in arms}): raise ValueError('Unknown --only arms')
    if args.replay:
        root=(out/'superseded'/args.revision).resolve()
        if root.parent!=(out/'superseded').resolve() or root.exists(): raise ValueError('Invalid or existing replay archive.')
        root.mkdir(parents=True);dump(root/'revision.json',dict(reason=args.revision_reason,affected=args.only))
        for aid in args.only:
            src=(out/'arms'/aid).resolve(); dst=(root/aid).resolve()
            if src.parent!=(out/'arms').resolve() or dst.parent!=root: raise ValueError('Unsafe receipt archive')
            if src.exists(): src.rename(dst)
    unity=args.unity.resolve(); targets=out/'targets';targets.mkdir(exist_ok=True)
    def launch(kind,tag,job):
        j=out/f'job-{tag}.json';log=out/f'unity-{tag}.log';
        if j.exists():
            if log.exists(): log.rename(log.with_suffix(f'.previous-{log.stat().st_mtime_ns}.log'))
            j.rename(j.with_suffix(f'.previous-{j.stat().st_mtime_ns}.json'))
        dump(j,job)
        cmd=[str(unity),'-batchmode','-force-d3d11','-job-worker-count','4','-projectPath',str(project),'-executeMethod',
             'LightingMvp.Editor.NativeRecoveryExperiment.BatchRun','-bbCase',kind,'-bbOutput',str(out),'-bbE27Job',str(j),
             '-bbE25Inputs',str(inputs),'-bbE28Targets',str(targets),'-bbE20Branch','blackbox','-bbE20BaseCommit',BASE,'-logFile',str(log)]
        proc=subprocess.run(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode: raise RuntimeError(f'{tag} Unity exit {proc.returncode}: {log}')
    if args.stages:
        stages=args.stages
    else:
        stages=['R','A1','D1','D1W','D2','D2X','C','C','A2','B','B2','D3','D3','D3','D4','D4','E1','E2','F']
    for idx,stage in enumerate(stages):
        dec,proof=choose(out,study);dump(out/'gates.json',dict(decisions=dec,measured=proof));
        selected=[dec[a['id']]['effective'] for a in arms if a['stage']==stage and (not args.only or a['id'] in args.only)
                  and dec[a['id']]['launch'] is True and not receipt(out,a)]
        if not selected: continue
        if stage in ('E1','E2'):
            if not proof['policy'] or not proof['direction']: raise ValueError('Independent evaluation cannot start before search and direction policy freeze.')
            decision=out/'independent-policy.json';snapshot={k:proof[k] for k in ('pool','policy','direction','b_stats')}
            if decision.exists() and digest(read(decision))!=digest(snapshot): raise ValueError('Independent validation policy was already frozen.')
            if not decision.exists(): dump(decision,snapshot)
        print(f'{stage}: {len(selected)} arms, preparing immutable RGB targets',flush=True)
        needed={a['case']:cases[a['case']] for a in selected}
        uncached=[c for c in needed.values() if not ((targets/'fixtures'/c['id']/'fixture.json').is_file() if c.get('e28Fixture') else (targets/(c['e28Target']+'.json')).is_file())]
        tag=f'{args.revision}-{idx:02}-{stage}'
        if uncached: launch('e28-capture', tag+'-targets',dict(cases=uncached,arms=[],source_sha256=code))
        frozen={}; running=[]
        for key,c in needed.items():
            if c.get('e28Fixture'):
                raw=read(targets/'fixtures'/c['id']/'fixture.json'); c=dict(c,**{k:v for k,v in raw.items() if k not in ('id','scene','mode','target','axes')})
            frozen[key]=c
        actual=[]
        for a in selected:
            c=frozen[a['case']]; failed=c.get('e28Failure')
            if not failed:
                t=read(targets/(c['e28Target']+'.json'));a=dict(a,target_sha256=t['hash'],frames_sha256=t['framesSha256'], initial_sha256=digest(c['initial']),truth_sha256=digest(c['truth']),
                    historic_exact_target=t['hash']==c.get('historical_target_sha256'))
                running.append(a)
            else:
                a=dict(a,sampling_failed=failed)
            actual.append(a)
        dump(out/f'frozen-{tag}.json',dict(cases=list(frozen.values()),arms=actual,code=code,policy=proof))
        for a in actual:
            if a.get('sampling_failed'):
                d=out/'arms'/a['id'];d.mkdir(parents=True,exist_ok=True)
                dump(d/'result.json',dict(id=a['id'],status='sampling_failed',reason=a['sampling_failed']))
        if running: launch('e27-run',tag,dict(cases=list(frozen.values()),arms=running,source_sha256=code))
        missing=[a['id'] for a in running if not receipt(out,a)]
        if missing: raise RuntimeError(f'{stage}: missing run receipts: {missing}')
        valid=[receipt(out,a) for a in running];print(f'{stage}: completed {sum(bool(completed(x)) for x in valid)}/{len(running)}, passed {sum(bool(passed(x)) for x in valid)}',flush=True)
    dec,proof=choose(out,study);dump(out/'gates.json',dict(decisions=dec,measured=proof))


if __name__=='__main__': main()
