"""Build an immutable training-only ledger. Never select a candidate using a held image."""
from e40_solve import setup,confirm,bindings,paired_checks
from e40_base import *
from blackbox_e38_o_inputs import pose
from blackbox_e37_o_report import rig_columns

def vec(rig):
    return np.array([[l['p'][x] for x in 'xyz']+[l['intensity']] for l in rig],'<f4')

def collect(which):
    folder=packs(which)
    refs=read(folder/'inputs.json')
    assert refs==bindings(which)
    reports=[]; audits=[]
    plan=list(order(which))
    if which=='p0': plan.extend((k,'A','AL7') for k in KEYS)
    for k,m,a in plan:
        ident=tag(which,k,m,a)
        base=k+'-'+m
        inp=refs[base]
        sel=read(folder/'starts'/(base+'.json'))
        pre=inp['prefix']
        elapsed=pre['seconds']
        n=pre['train_cameras']
        start=dict(stage='S0',rig=sel['rig'],seconds=elapsed,images=n,F=None)
        common=dict(id=ident,phase=which,key=k,scene=k.split('-')[0],material=m,method=a,
                    start=inp['start'],target=inp['target'],prefix=pre)
        first=None
        if a=='AL7':
            d=folder/'estimates'/(base+'-AL7-3')
            r=read(d/'solution.json')
            assert r['target_sha']==inp['target'] and r['log_sha']==digest(d/'trace.jsonl')
            seq=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()]
            events=[dict(stage='adam-'+str(t['epoch']),seconds=t['charged_s'],images=n,F=t['mse'],rig=pose(t['xyz_i']))
                    for t in seq if t['stage']=='fixed']
            assert np.allclose(vec(events[0]['rig']),vec(sel['rig']),rtol=1.e-6)
            first=events[1] if len(events)>1 else None
            stop=r['stop']
            cost=dict(seconds=r['charged_s'],images=n,hard=0,off=0,models=0,blocked=0,
                      accepted=None,updates=len(events)-1)
            extra=dict(initial_frame=None)
        else:
            d=folder/'solve'/ident
            r=read(d/'result.json')
            assert r['target_hash']==inp['target'] and r['method']==a
            assert np.allclose(vec(sel['rig']),vec(r['initial']),atol=1.e-6)
            scores=rows(d/'scores.csv')
            events=[dict(stage=t['stage'],seconds=elapsed+float(t['elapsed_s']),images=n+int(t['cameras']),
                         F=float(t['F']),rig=rig_columns(t['rig_xyzI'])) for t in scores]
            trials=rows(d/'trust-trials.csv')
            accept=next((t for t in trials if t['accepted']=='1'),None)
            if accept:
                first=next(t for t in events if t['images']==n+12+3*int(accept['query']))
                assert np.isclose(first['F'],float(accept['F'])-float(accept['actual']),atol=1.e-8)
                first=dict(first,trial=accept)
            stop=r['stop']
            setup_cost=charge(d)
            cost=dict(seconds=elapsed+setup_cost['total_s'],images=n+int(setup_cost['images']),
                    hard=r['hard_cameras'],off=r['off_cameras'],models=r['models'],blocked=r['blocked_columns'],
                    accepted=r['accepted'],updates=None)
            assert cost['images']==n+r['total_cameras']
            extra=dict(initial_frame=digest(d/'center.rgb'),J=digest(d/'J.f32'))
            if a=='C3':
                a1=folder/'solve'/tag(which,k,m,'H1')
                audits.append(dict(key=k,material=m,**paired_checks(d,a1)))
        checks={}
        for sec in (60,120,300):
            valid=[e for e in events if e['seconds']<=sec]
            chosen=min(valid,key=lambda e:e['F']) if valid else (start if elapsed<=sec else None)
            if chosen:
                chosen=dict(chosen,images_at_cap=max([e['images'] for e in valid]+[n]))
                if a!='AL7':
                    reached=[n+int(v['cameras']) for v in rows(d/'draws.csv') if elapsed+float(v['elapsed_s'])<=sec]
                    chosen['images_at_cap']=max([n]+reached)
            checks[str(sec)]=chosen
        best=checks['300']
        reports.append(dict(**common,**extra,cost=cost,stop=stop,first=first,S0=start,checks=checks,
                         initial_F=events[0]['F'],rig=best['rig'] if best else None,
                         final_F=best['F'] if best else None,legal=bool(best),in_budget=cost['seconds']<=300))
    return reports,audits

def seal(which):
    setup()
    confirm()
    path=packs(which)/'sealed.json'
    reports,audits=collect(which)
    if path.exists():
        assert read(path)['results']==reports
    else:
        save(path,dict(utc=now(),lock=digest(W/'lock.json'),results=reports,checks=audits))
    save(D/('seal-'+which+'.json'),dict(utc=read(path)['utc'],sha256=digest(path),count=len(reports)))
    print(which,'sealed',len(reports),sum(r['cost']['seconds'] for r in reports))

if __name__=='__main__': seal('p0')
