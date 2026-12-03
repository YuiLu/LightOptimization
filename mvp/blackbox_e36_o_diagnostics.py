"""E36 fixed states, conditional eligibility, and independent post-run camera readback."""
from collections import defaultdict
import math

import numpy as np

from blackbox_e26 import read, rows
from blackbox_e29 import sha
from blackbox_e30 import freeze
from blackbox_e32_o_report import verify_native
from blackbox_e35_o_diagnostics import vector
from blackbox_e35_o_report import clipping, physical_matching, f64
from blackbox_e36_o import (SEEDS, S_STATES, SPOT_STALL, STAGES, historical_arm, pin_target, run_group, sample_starts, setup)

ADDITIONS = ("Editor/E36Diagnostics.cs","Editor/E36Stall.cs","Editor/E27Study.cs","Editor/E27Search.cs",
             "Editor/E28Search.cs","Runtime/ImageJacobianLmTrustRegion.cs")


def online(out, stage):
    plan=read(out/f"realized-{stage}.json")
    for a in plan["arms"]:
        p=out/f'arms/{a["id"]}'
        r=read(p/"result.json")
        c=plan['cases'][a['case']]
        if r["status"]!="completed" or r["sourceSha256"]!=plan["code"]: raise ValueError(f"No frozen native result: {p}")
        candidates, inputs=verify_native(a,c,r,p)
        yield a,p,r,c,candidates,inputs


def resolved(out, arm):
    for _,p,r,c,b,_ in online(out,"U"):
        if p.name==arm: return p,r,c,b
    raise KeyError(arm)


def margin(a,b,center):
    noise=max(max(z)-min(z) for z in (a,b,center))
    return min(a)-max(b),max(1e-12,1e-9*max(center),3*noise),noise


def shadow_gate(out):
    records=[]
    for tag in S_STATES:
        arm=f'S3-{tag}'; p=out/f"arms/{arm}"
        audits=rows(p/"e36-jd-fixed.csv")
        axis=[a for a in audits if a['kind']=='axis']
        change=[a for a in axis if a['j0_source']!=a['jd_source']]
        if len(axis)!=48 or len(change)!=6 or any(a['center_equal']!='1' for a in axis) or any(a['coordinate'] not in {'SpotTangentU','SpotTangentV'} for a in change):
            raise ValueError(f"Unexpected JD parity: {arm}")
        center=vector(next(z['repeat_F'] for z in audits if z['kind']=='repeat_noise'))
        by=defaultdict(dict)
        for z in rows(p/"e36-jd-proposals.csv"):
            if z['status']=='legal':
                zz=vector(z['repeat_F'])
                if len(zz)!=3: raise ValueError(f"Missing endpoint repeats: {arm}")
                by[z['model']].setdefault(z['theta'],(z['fraction'],zz))
        cost=min(len(by['J0']),len(by['JD']))
        if not cost:
            records.append(dict(state=tag,status="no_comparable_legal_endpoint",jd_win=False)); continue
        # Fractions are inserted in descending pre-registered order; compare equal distinct costs.
        p0,a=min(list(by['J0'].values())[:cost],key=lambda w:np.mean(w[1]))
        pd,b=min(list(by['JD'].values())[:cost],key=lambda w:np.mean(w[1]))
        gain,limit,noise=margin(a,b,center)
        records.append(dict(state=tag,status="paired",J0_fraction=p0,JD_fraction=pd,center=center,J0=a,JD=b,
                            equal_distinct_endpoint_cost=cost,margin=gain,threshold=limit,repeat_noise=noise,jd_win=gain>limit))
    return dict(status="triggered" if sum(z['jd_win'] for z in records)>=2 else "not_triggered",states=records)


def terminal_state(p,r):
    if r['stop']!='no_decreasing_step': return None
    trace=rows(p/'e33-unfreeze.csv')
    model=next((z for z in reversed(trace) if z['event']=='model'),None)
    if model is None: return None
    branch=rows(p/'branch-trace.csv')
    skip=['nonpositive_prediction','infeasible']
    terminal=next((z for z in reversed(branch) if z['model']==model['models'] and z['source']=='full' and
                         z['accepted']=='0' and z['legal']=='1' and z['status'] not in skip and math.isfinite(float(z['actual']))),None)
    if terminal is None: return None
    t=next(z for z in reversed(trace) if z['models']==model['models'] and z['images']==terminal['cameras'] and z['theta']==terminal['theta'] and z['event']==terminal['status'])
    center=vector(model['theta']); endpoint=vector(terminal['theta'])
    if not all(i=='1' for i in model['mask'].split(';')): return None
    if terminal['theta']==model['theta']: return None
    e=dict(origin=r['id'],mask=[i=='1' for i in model['mask'].split(';')],step=vector(terminal['step_normalized']),endpoint=endpoint,
           gram=vector(model['gram']),gradient=vector(model.get('gradient','')),dampingScale=vector(model['damping_scale']),
           lambda_=float(t['lambda']),positionRadius=float(t['position_radius']),intensityRadius=float(t['intensity_radius']),
           centerF=float(terminal['branch_before']))
    e['lambda']=e.pop('lambda_')
    return center,e,dict(model=int(model['models']),queries=int(terminal['cameras']),status=terminal['status'],constraint=terminal['constraint'],
                         shrinks=int(terminal['shrinks']),actual=float(terminal['actual']),predicted=float(terminal['predicted']),rho=float(terminal['rho']),
                         center_float64_sha256=f64(center),endpoint_float64_sha256=f64(endpoint))


def stall_inputs(args, mixed):
    out=args.output
    p,r,c,proof=historical_arm(SPOT_STALL)
    old=pin_target(args,c['e28Target'])
    stop=terminal_state(p,r)
    if stop is None: raise ValueError("Archived double Spot is not a terminal full LM state")
    mixed_state=None
    for a,p2,r2,c2,b,_ in mixed:
        if c2['e35Distribution']!='B' or physical_matching(c2,r2['final'],read(p2/'scene.json'))['same_type_full_pass']: continue
        native=terminal_state(p2,r2)
        if native is None: continue
        mixed_state=(native,c2,p2)
        break
    if mixed_state is None: raise ValueError("No qualifying GT-B failed terminal state")
    (center2,e2,s2),c2,p2=mixed_state
    center,e,s=stop
    freeze(out/'stall-inputs.json',dict(spot=dict(state=e,selection=s,center=center,published_ledger=proof,published_target=old),
                     mixed=dict(state=e2,selection=s2,center=center2,ledger={n:sha(p2/n) for n in
                       ('result.json','branch-trace.csv','e33-unfreeze.csv','budget-queries.csv','budget-candidates.csv')})))
    return {'spot':dict(c,initial=center,e36Stall=e,e28Fixture=""),'mixed':dict(c2,initial=center2,e36Stall=e2,e28Fixture="")}


def stall_gate(out):
    states=[]
    for s in ('spot','mixed'):
        p=out/f'arms/T-{s}'; tab=rows(p/'e36-stall-probes.csv')
        m=rows(p/'e36-stall-model.csv')[0]
        if m['parity']!='1' or len([z for z in tab if z['kind'] in {'P','D','I','C','Q1','Q2'}])!=24:
            raise ValueError(f"Incomplete T probes: {s}")
        center=vector(next(z['repeat_F'] for z in tab if z['kind']=='center'))
        record=dict(state=s,origin=m['origin'],gradient_source=m['gradient_source'],legal_probes=sum(z['status']=='legal' for z in tab),
                    unique_probe_frames=sum(int(z['images']) for z in tab if z['status']=='legal'),status="not_triggered",verified_descent=False)
        best=next((z for z in tab if z['kind'].startswith('best_')),None)
        if best:
            b=vector(best['repeat_F']); gain,limit,noise=margin(center,b,center)
            record.update(kind=best['kind'],margin=gain,threshold=limit,repeat_noise=noise,repeat_center=center,repeat_endpoint=b,
                          predicted=float(best['predicted']),actual=float(best['actual']),rho=float(best['rho']) if math.isfinite(float(best['rho'])) else None,
                          held=[vector(best['held_v5_raw']),vector(best['held_v6_raw'])],step=vector(best['step']),theta=vector(best['theta']),verified_descent=gain>limit)
            if gain>limit: record['status']='triggered'
        states.append(record)
    return states


def correction_gate(out, prefix):
    result=[]
    for state in ('spot','mixed'):
        p=out/f'arms/{prefix}-{state}'
        tab=rows(p/'e36-scale-sweep.csv')
        directions=sorted({z['direction'] for z in tab if z['status']=='stable_pair'})
        result.append(dict(state=state,stable_directions=directions,pairs=sum(z['status']=='stable_pair' for z in tab),rows=len(tab)))
    return dict(status="triggered" if all(z['stable_directions'] for z in result) else "not_triggered",states=result)


def checkpoint_plan(out, records, jd=False):
    groups=defaultdict(list)
    for a,p,r,c,b,inp in records:
        groups[(c['e35NominalSeed'],c['e35Distribution'])].append((a,p,r,c,b,inp))
    keys={}; entries=[]; waypoints=[]
    for (seed,dist),rr in groups.items():
        poses={}; c=rr[0][3]; tag=f'{"S4-check" if jd else "U-check"}-{seed}-{dist}'
        common_t=min(item[2]['optimizationSeconds'] for item in rr)
        common_i=min(item[2]['cameras'] for item in rr)
        time_grid=sorted(set([min(common_t,t) for t in (10,30,60,120,180,240,300)]))
        image_grid=sorted(set([max(3,int(common_i*x)//3*3) for x in (.25,.5,1)]))
        for a,p,r,c,b,_ in rr:
            scene=read(p/'scene.json'); cache={}
            for kind,grid,field in (('seconds',time_grid,'completed_s'),('images',image_grid,'images'),('seconds_carry_forward',[300],'completed_s')):
                for mark in grid:
                    best=min((z for z in b if float(z[field])<=mark),key=lambda z:float(z['f']),default=None)
                    if best is None: raise ValueError(f"No eligible initial checkpoint: {a['id']}")
                    key=f64(vector(best['theta'])); label=f'p_{key[:20]}'
                    poses[label]=best['theta']
                    if key not in cache: cache[key]=physical_matching(c,vector(best['theta']),scene)
                    waypoints.append(dict(arm=a['id'],eval_arm=tag,pose_id=label,budget_kind=kind,budget=mark,
                                          carried_forward=kind=='seconds_carry_forward' and mark>r['optimizationSeconds'],
                                          F=float(best['f']),candidate_images=int(best['images']),completed_s=float(best['completed_s']),
                                          pose_float64_sha256=key,**cache[key]))
            if jd:
                final=min(b,key=lambda z:float(z['f']))
                label='repeat_'+a['id']; poses[label]=final['theta']; keys[a['id']]=(tag,label)
        entries.append((tag,dict(c,e35RetakeLabels=list(poses),e35RetakeRigs=list(poses.values())),"e36-checkpoints",{}))
    freeze(out/("checkpoints-jd-plan.json" if jd else "checkpoints-u-plan.json"),waypoints)
    return entries,keys


def interaction_gate(out, keys, jd_records, main):
    records=[]; nr=0; n_lost=0; fast=[]; held_ok=True
    lookup={p.name:(r,c,p) for _,p,r,c,_,_ in [*jd_records,*main]}
    for ident,(audit,label) in keys.items():
        if not ident.startswith('S4-'): continue
        base='U-'+ident.removeprefix('S4-').removesuffix('-JD')
        r0,c0,p0=lookup[base]; r1,c1,p1=lookup[ident]
        s0=physical_matching(c0,r0['final'],read(p0/'scene.json'))['same_type_full_pass']
        s1=physical_matching(c1,r1['final'],read(p1/'scene.json'))['same_type_full_pass']
        n_lost+=int(s0 and not s1 and '-U4-' in ident); nr+=int(s1 and not s0)
        audit0,label0=keys[base]
        assert audit==audit0
        tab=rows(out/f'arms/{audit}/e36-checkpoint-views.csv')
        held=[]
        for v in ('5','6'):
            x=[float(z['raw']) for z in tab if z['view']==v and z['pose_id']==label0]
            y=[float(z['raw']) for z in tab if z['view']==v and z['pose_id']==label]
            if min(len(x),len(y))!=3: raise ValueError("Missing held repeats")
            lim=max(1e-12,3*(max(x)-min(x)),3*(max(y)-min(y)))
            regress=np.mean(y)-np.mean(x)>lim
            held_ok&=not regress
            held.append(dict(view=int(v),J0=x,JD=y,limit=lim,regression=bool(regress)))
        speed=s0 and s1 and r0['firstIncumbentSeconds']>0 and r1['firstIncumbentSeconds']>=0 and r1['firstIncumbentSeconds']<=.8*r0['firstIncumbentSeconds'] and r1['firstIncumbentCamera']<=.8*r0['firstIncumbentCamera']
        if '-U4-' in ident: fast.append(speed)
        records.append(dict(arm=ident,control=base,J0_pass=s0,JD_pass=s1,faster_20pct=speed,held=held))
    ok=n_lost==0 and held_ok and (nr>0 or len(fast)==2 and all(fast))
    return dict(status='met' if ok else 'not_met',new_recovery=nr,lost_recovery=n_lost,held_ok=held_ok,pairs=records)


def secondary(args,source,d,starts,main):
    out=args.output
    rule=read(out/'secondary-design.json')
    summary={}; changes=[]
    for a,p,r,c,_,_ in main:
        summary[c['e35NominalSeed'],c['e35Distribution'],a['e33Unlock']]=(physical_matching(c,r['final'],read(p/'scene.json'))['same_type_full_pass'],r['heldRaw'])
        if c['e35Distribution']!='B' or a['e33Unlock'] not in (4,5): continue
        if summary[c['e35NominalSeed'],c['e35Distribution'],a['e33Unlock']][0]: continue
        layout=rows(p/'layout-audit.csv'); traces=rows(p/'e33-unfreeze.csv')
        switches={z['models']:z for z in traces if z['event']=='model' and '1' in z['new_axis_mask'].split(';')}
        firsts={}
        for z in rows(p/'branch-trace.csv'):
            if z['model'] in switches and z['source']=='full': firsts.setdefault(z['model'],z)
        affected=[]
        for model,q in firsts.items():
            s=switches[model]
            t=next(z for z in traces if z['models']==model and z['images']==q['cameras'] and z['event']==q['status'] and z['theta']==q['theta'])
            IDs=[i for i,z in enumerate(s['new_axis_mask'].split(';')) if z=='1']
            by=defaultdict(list); unclipped=vector(q['unclipped_step'])
            pr=float(t['position_radius']); ir=float(t['intensity_radius']); active=[x=='1' for x in s['mask'].split(';')]
            for i,l in enumerate(layout):
                kind=l['coordinate']; group='P' if kind in 'XYZ' else 'D' if kind.startswith('SpotTangent') else 'I' if kind=='LogIntensity' else 'C'
                if active[i]: by[l['lamp'],group].append(i)
            axes=[]
            for (_,block),jj in by.items():
                released=[i for i in jj if i in IDs]
                if not released: continue
                def norm(ids): return math.sqrt(sum((unclipped[i]*(float(layout[i]['maximum'])-float(layout[i]['minimum'])))**2 for i in ids))
                if block in 'PD':
                    # Direction is limited by the world-angle radius, position by each lamp's XYZ norm.
                    c0=.24 if block=='P' else 10.; c1=pr if block=='P' else min(30.,10*ir/.28)
                    old=min(1.,c1/max(1e-30,norm(jj))); new=min(1.,c0/max(1e-30,norm(released)))
                    if abs(old-new)>1e-6: axes.extend(released)
                else:
                    for i in released:
                        l=layout[i]; initial=float(l['initial_radius']); unit=float(l['maximum'])-float(l['minimum'])
                        live=min(float(l['max_radius']),initial*ir/.28)
                        if abs(min(abs(unclipped[i]),live/unit)-min(abs(unclipped[i]),initial/unit))>1e-9: axes.append(i)
            if axes: affected.append(dict(model=int(model),groups=s['groups'],axes=axes,position_radius=pr,intensity_radius=ir))
        changes.append(dict(arm=a['id'],models=affected,qualifies=len(affected)>=2))
    useful=[]; lost=[]; held=[]
    for seed in SEEDS:
        b=[summary[seed,'B',u][0] for u in (0,1,5)]
        a=[summary[seed,'A',u] for u in (0,1,5)]
        if b[2] and not any(b[:2]): useful.append(seed)
        if any(x[0] for x in a[:2]) and not a[2][0]: lost.append(seed)
        if a[2][1]>1.25*min(x[1] for x in a[:2])+1e-12: held.append(seed)
    qualified=[z['arm'] for z in changes if z['qualifies']]
    rep=bool(useful and not lost and not held)
    runradius=len(qualified)>=2
    g=dict(replication=dict(status='triggered' if rep else 'not_triggered',new_B=useful,lost_A=lost,A_held_regression=held),
           radius=dict(status='triggered' if runradius else 'not_triggered',preflight=changes,selected=qualified[:2] if runradius else []))
    freeze(out/'gate-u-secondary.json',g)
    if rep:
        seed=rule['u5_independent']['seed']; dd=dict(d,tiers=d['tiers']|{str(seed):d['tiers']['35023']})
        new=sample_starts(args,source,dd,(seed,),"replication-starts.json")
        run_group(args,source,'U-replicate',[(f'UR-{seed}-{dist}-U{u}',new[f'{seed}-{dist}'],'e33-unlock',dict(e33Unlock=u)) for dist in 'AB' for u in STAGES])
    if runradius:
        wanted=set(qualified[:2])
        run_group(args,source,'U-radius',[(f"{a['id']}-current",c,'e33-unlock',dict(e33Unlock=a['e33Unlock'],e35CurrentNewAxisRadius=True))
                                         for a,p,r,c,_,_ in main if a['id'] in wanted])


def diagnostics(args,d):
    out=args.output
    if d!=read(out/'manifest-design.json'): raise ValueError("Preregistration mismatch")
    main=list(online(out,'U'))
    if [p.name for _,p,*_ in main]!=[a['id'] for a in d['U']]: raise ValueError("Incomplete main matrix")
    starts=read(out/'frozen-starts.json')
    args.revision='e36-d2'; source=setup(args,ADDITIONS)
    run_group(args,source,'S3',[(f'S3-{tag}',starts[tag],'e36-shadow',{}) for tag in S_STATES])
    s=shadow_gate(out); freeze(out/'gate-s3.json',s)
    print(f"S3: {sum(z['jd_win'] for z in s['states'])}/3, {s['status']}",flush=True)
    if s['status']=='triggered':
        run_group(args,source,'S4',[(f'S4-{seed}-A-U{u}-JD',starts[f'{seed}-A'],'e33-unlock',dict(e33Unlock=u,e35Columns='JD')) for seed in SEEDS for u in (0,4)])
    t=stall_inputs(args,main)
    run_group(args,source,'T',[(f'T-{name}',case,'e36-stall',{}) for name,case in t.items()])
    tg=stall_gate(out); freeze(out/'gate-t.json',tg)
    print(f"T: {sum(z['verified_descent'] for z in tg)}/2 reproducible descents",flush=True)
    rescue=[(f"T-rescue-{z['state']}",t[z['state']],'e33-unlock',dict(e36RescueStep=z['step'])) for z in tg if z['verified_descent']]
    if rescue: run_group(args,source,'T-online',rescue)
    c={'spot':t['spot'],'mixed':starts['35023-B']}
    run_group(args,source,'C',[(f'C-{name}',case,'e36-scale',{}) for name,case in c.items()])
    cg=correction_gate(out,'C'); freeze(out/'gate-c.json',cg)
    if cg['status']=='triggered':
        run_group(args,source,'C2',[(f'C2-{name}',case,'e36-scale',dict(e36CompareCorrections=True)) for name,case in c.items()])
    print(f"C: {cg['status']}; online C2 not authorized",flush=True)
    views,_=checkpoint_plan(out,main)
    run_group(args,source,'U-check',views)
    if s['status']=='triggered':
        jd=list(online(out,'S4'))
        subset=[entry for entry in main if entry[3]['e35Distribution']=='A' and entry[0]['e33Unlock'] in (0,4)]
        views,keys=checkpoint_plan(out,[*subset,*jd],jd=True)
        run_group(args,source,'S4-check',views)
        ig=interaction_gate(out,keys,jd,main); freeze(out/'gate-s4.json',ig)

    secondary(args,source,d,starts,main)
