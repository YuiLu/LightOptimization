"""Pre-registered E29 gates and Gram-only analyses. No decisions feed native scoring."""
import csv
import math
from pathlib import Path
from statistics import median

import numpy as np

RANK_TOL = 1e-9  # Relative eigenvalue cutoff on the normal matrix, not singular values.


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def numbers(value):
    return np.array([float(v) for v in value.split(';') if v], dtype=np.float64)


def serialize(v):
    return ';'.join(format(float(x),'.17g') for x in np.ravel(v))


def gram_parts(normal, layout):
    n=int(normal['dimension']); s=numbers(normal['trust_scale']); g=numbers(normal['normalized_gram']).reshape(n,n)
    gs=g*s[:,None]*s[None,:]
    eig, v=np.linalg.eigh(gs); pos=np.maximum(eig,0)
    keep=pos>max(1e-30,pos[-1]*RANK_TOL)
    # J ~= U*sqrt(Lambda)*V.T; common U drops out of every projection and angle.
    # Retain all nonnegative modes for energy, truncate only when inverting subspaces.
    j=np.sqrt(pos)[:,None]*v.T
    expected={'position':{'PositionX','PositionY','PositionZ','WorldX','WorldY','WorldZ','X','Y','Z'},
              'direction':{'SpotTangentU','SpotTangentV'},'intensity':{'LogIntensity'},
              'chroma':{'LogRedGreen','LogBlueGreen','Mired'},'outer':{'OuterAngle'},'inner':{'InnerAngle'}}
    idx={b:[i for i,q in enumerate(layout) if q['coordinate'] in keys] for b,keys in expected.items()}
    # Layout enum names are part of the receipt. First three axes need not be present.
    missing={q['coordinate'] for q in layout}-set().union(*expected.values())
    if missing: raise ValueError(f'Unknown layout coordinate(s): {missing}')
    owners=np.array([q['lamp'] for q in layout]); mask=owners[:,None]!=owners[None,:]
    def spec(g0):
        w=np.linalg.eigvalsh(g0); p=np.maximum(w,0); ok=p>max(1e-30,p[-1]*RANK_TOL)
        return dict(eigen=serialize(w),singular=serialize(np.sqrt(p)),rank=int(ok.sum()),condition=float(np.sqrt(p[-1]/p[ok][0])) if ok.any() else math.inf)
    result=dict(arm=normal['arm'],state=normal['state'],dimension=n,f=normal['f'],rank_cutoff=RANK_TOL,
                encoded_column_norms=serialize(np.sqrt(np.maximum(0,g.diagonal()))),
                trust_column_norms=serialize(np.sqrt(np.maximum(0,gs.diagonal()))), trust_scale=normal['trust_scale'],
                cross_lamp_frobenius=float(np.linalg.norm(gs[mask])/max(1e-30,np.linalg.norm(gs))),
                weakest_nonzero_vector=serialize(v[:,np.flatnonzero(keep)[0]]) if keep.any() else '')
    for tag, H in [('encoded',g),('trust',gs)]: result.update({tag+'_'+k:v for k,v in spec(H).items()})
    def basis(M):
        u,w,_=np.linalg.svd(M,full_matrices=False)
        return u[:,w>max(1e-15,w[0]*math.sqrt(RANK_TOL))] if len(w) else u
    def pair(left,right):
        q=j[:,left]; r=j[:,right]; u=basis(q); v2=basis(r)
        can=np.linalg.svd(u.T@v2,compute_uv=False); maxcan=float(can[0]) if len(can) else math.nan
        residual=q-v2@(v2.T@q); denom=np.linalg.norm(q)
        return dict(canonical=maxcan,remaining=float(np.linalg.norm(residual)/denom) if denom else math.nan,
                    remaining_energy=float(np.sum(residual**2)/denom**2) if denom else math.nan,
                    cross_frobenius=float(np.linalg.norm(q.T@r)/max(1e-30,np.linalg.norm(q)*np.linalg.norm(r))))
    parts=[]
    for b,left in idx.items():
        right=[i for i in range(n) if i not in left]
        if left and right: parts.append(dict(arm=normal['arm'],part=b,compared_with='all_other',**pair(left,right)))
    for b,c in [('direction','position'),('position','intensity'),('intensity','outer'),('intensity','inner'),('inner','outer')]:
        if idx[b] and idx[c]: parts.append(dict(arm=normal['arm'],part=b,compared_with=c,**pair(idx[b],idx[c])))
    return result, parts


def decide(out, arms, get):
    """Return decisions only after all comparison receipts for a gate are present."""
    from blackbox_e29 import A, CONE, MIX, SEEDS, SPOT
    index={a['id']:a for a in arms}
    def r(aid): return get(index[aid].get('reuse',aid)) if aid in index else None
    def complete(items): return all(x and x.get('status')=='completed' for x in items)
    def passed(x): return bool(x and x.get('status')=='completed' and x.get('pass'))
    def arm_rows(id,name):
        p=out/'arms'/index[id].get('reuse',id)/name if id in index else None
        return rows(p) if p and p.is_file() else []
    decisions={}
    def set_gate(name,ready,proof,selected,reason):
        decisions[name]=dict(ready=ready,evidence=proof,selected=list(selected),reason=reason)
    a_inputs={case:([r(f'A-{case}-A{i}') for i in range(2)],
        {i:[r(f'A-{case}-A{i}-s{s}') for s in SEEDS] for i in (2,3)}) for case in A}
    ready=all(complete(b) and all(map(complete,u.values())) for b,u in a_inputs.values())
    a_stats={}; long_tail=[]; newly=[]
    if ready:
        for case,(b,u) in a_inputs.items():
            record={str(i):sum(map(passed,value)) for i,value in u.items()};a_stats[case]=record
            if case!='CF-O' and not any(map(passed,b)) and max(record.values())>=2: newly.append(case)
            tail=0
            if case!='CF-O' and not any(map(passed,b)) and max(record.values())>0:
                for i in (2,3):
                    for seed in SEEDS:
                        result=r(f'A-{case}-A{i}-s{seed}'); hand=arm_rows(result['id'],'cma-handoff.csv')
                        if not hand: continue
                        h=hand[0]; mark=int(h['prefix_cameras'])+int(h['cma_cameras']); remain=result['cap']-mark
                        if result['stop']=='budget' and int(h['lm_cameras'])>=.9*remain and float(h['lm_f'])<.9*float(h['handoff_f']): tail+=1
                if tail>=2: long_tail.append((tail,case))
    set_gate('cma-budget-tail',ready,dict(seeds=a_stats,novel_majorities=newly,candidate_mainline=len(newly)>=2 and a_stats['CF-O']['2']>=2 if ready else None),
        [case for _,case in sorted(long_tail,key=lambda p:(-p[0],p[1]))[:2]],'At least two improving budget-limited seeded refinements on a newly helped start.')
    mixes=[[r(f'C-ladder-{case}-{p}') for case in MIX[j:j+2] for p in ('B4','C3-A')] for j in (0,2)]
    mixed_ready=all(map(complete,mixes)); mixed_pass=[sum(map(passed,p)) for p in mixes]
    set_gate('seven-light-mixed',mixed_ready,dict(fixed_color=mixed_pass[0],arbitrary_color=mixed_pass[1]),
        ['complex-mix-W-p1','complex-mix-W-p2','complex-mix-split-p1','complex-mix-split-p2'] if mixed_ready and all(mixed_pass) else [],'At least one full rig recovery per fixed-color and arbitrary-color mode.')
    beam=[]; b_proof={}
    for case in SPOT:
        aid=f'B-{case}-at-final-C3-A'; t=arm_rows(aid,'spot-normal.csv'); l=arm_rows(aid,'layout-audit.csv'); scan=arm_rows(aid,'weak-direction-scan.csv')
        if not t or not l or not scan: continue
        sp,blocks=gram_parts(t[0],l); f=float(sp['f']); weak=[]
        for row in scan:
            if row['legal']!='1': continue
            move=max(numbers(row['absolute_cm']),default=0)>=5 or max(numbers(row['direction_deg']),default=0)>=3
            if move and abs(float(row['measured_f'])-f)<=max(1e-4,.05*f): weak.append(float(row['scale']))
        coupling=any(q['part']=='direction' and (q['compared_with']=='position' and q['canonical']>=.95 or q['compared_with']=='all_other' and q['remaining']<.2) for q in blocks)
        b_proof[case]=dict(coupled=coupling,weak_scales=weak)
        if case!=SPOT[-1] and coupling and weak: beam.append(case)
    set_gate('beam-plane-coupling',len(b_proof)==len(SPOT),b_proof,beam[:2]+[SPOT[-1]] if len(beam)>=2 else [],
             'Direction/position canonical >=0.95 or residual norm <0.2; legal >=5cm or >=3deg changes F by <=max(1e-4,5%).')
    cone=[]; c_proof={}
    for case in CONE:
        rr=[r(f'C-cone-{case}-C3-{m}') for m in ('H1','C3')]; aid=f'B-{case}-at-final-H1'
        t=arm_rows(aid,'spot-normal.csv'); l=arm_rows(aid,'layout-audit.csv')
        if not complete(rr) or not t or not l: continue
        _, blocks=gram_parts(t[0],l)
        can=next(q['canonical'] for q in blocks if q['part']=='inner' and q['compared_with']=='outer')
        fail=not any(map(passed,rr)); c_proof[case]=dict(canonical=can if math.isfinite(can) else None,both_failed=fail)
        if fail and can>=.95: cone.append(case+'-C3')
    set_gate('cone-compensation',len(c_proof)==len(CONE),c_proof,cone,'Both 8D arms fail and inner/outer canonical correlation >=0.95.')
    point=('OK20','color-full-911-xyziuv','complex-GT-P42'); d_ready=True; d_stats={}
    for j in (1,2,3):
        refs=[r(f'D-{c}-C3-D0') for c in point]; tests=[r(f'D-{c}-C3-D{j}') for c in point]
        if not complete(refs+tests): d_ready=False; continue
        pairs=[(a,b) for a,b in zip(refs,tests) if passed(a)]
        stable=bool(pairs) and all(passed(b) for a,b in pairs)
        vals=[(b['firstIncumbentCamera']/a['firstIncumbentCamera'], b['optimizationSeconds']/a['optimizationSeconds'])
              for a,b in pairs if passed(b) and a['firstIncumbentCamera']>0 and a['optimizationSeconds']>0]
        d_stats[str(j)]=dict(passes=sum(map(passed,tests)),preserved=stable,n=len(vals),
                              camera_ratio=median(x[0] for x in vals) if vals else None,wall_ratio=median(x[1] for x in vals) if vals else None)
    def speed(d):
        return d['preserved'] and d['n']>=2 and min(d['camera_ratio'],d['wall_ratio'])<=.8 and max(d['camera_ratio'],d['wall_ratio'])<=1.1
    set_gate('point-secant-speedup',d_ready,d_stats,[A[6],A[7]] if any(speed(d_stats[j]) for j in ('1','2') if j in d_stats) else [],
             'At least two successful controls retained; >=20% first-incumbent or wall-time gain and other metric <=1.10x.')
    visibility={}; choices=[]
    for case in (MIX[0],MIX[3]):
        baseline=[r(f'C-ladder-{case}-{m}') for m in ('C3-A','B4')]
        off=r(f'C-off-{case}-Off-Off')
        proof=b_proof.get(case)
        if not complete([*baseline,off]) or proof is None: continue
        evidence=dict(hard_passes=sum(map(passed,baseline)),off_pass=passed(off),hard_weak_scan_points=len(proof['weak_scales']))
        visibility[case]=evidence
        if not evidence['hard_passes'] and evidence['off_pass'] and evidence['hard_weak_scan_points']: choices.append(case)
    set_gate('l6-like-visibility',len(visibility)==2,visibility,choices,
             'Both matched Hard methods fail, matched Off succeeds and the legal Hard scan exhibits a weak large displacement. This is a discriminator, not a causal attribution.')
    profile={}
    for case in (MIX[0],MIX[3]):
        for device in ('CPU','GPU'):
            for repetition in (1,2):
                arm=f'G-runtime-{case}-{device}-{repetition}'
                tt=arm_rows(arm,'profiling.csv')
                if len(tt)==1 and complete([r(arm)]) and float(tt[0]['opt_wall_s'])>0:
                    profile[arm]=float(tt[0]['gram_gradient_s'])/float(tt[0]['opt_wall_s'])
    gpu_cases=[case for case in (MIX[0],MIX[3]) if all(profile.get(f'G-runtime-{case}-GPU-{repetition}',0)>.2 for repetition in (1,2))]
    set_gate('gpu-gram-profile',len(profile)==8,profile,gpu_cases,
             'Both GPU repeats of a high-dimensional case must show >20% online Gram/gradient. Resident columns are additionally required to avoid transfer in an equivalence audit.')
    return decisions
