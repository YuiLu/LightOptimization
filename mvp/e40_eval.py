"""Independent native deployment. Require all returns to have been sealed before reading GT."""
from e40_base import *
from e40_metrics import edit,bottleneck,comparisons,decide
from e39_metrics import data,frame,mat,compact
from e40_solve import overlay,staged,P,host,pool,stable,acq

def opened(which):
    f=packs(which)/'sealed.json'
    assert read(D/('seal-'+which+'.json'))['sha256']==digest(f)
    assert read(f)['lock']==digest(W/'lock.json')
    assert digest(E/'rigs.json')==read(D/'protocol.json')['gt_hash']
    return read(f)['results'],read(E/'rigs.json')

def participants(which):
    records,truth=opened(which)
    by={}
    for r in records:
        k,m=r['key'],r['material']
        key=tag(which,k,m,'S0')
        for ident,stage,rig in [(key,'S0',r['S0']['rig']),(r['id'],'final',r['rig'])]:
            if not rig: continue
            plan=dict(id=ident,key=k,scene=r['scene'],phase=which,stage=stage,fit=m,rig=rig)
            if ident in by: assert by[ident]==plan
            by[ident]=plan
    return list(by.values()),truth

def variants(rec):
    if rec['stage']=='S0': return rec['fit']
    return 'ABCDI' if rec['fit']=='A' else 'CAD'

def location(which,m,ident):
    return E/(which+'-'+m)/ident

def render(which):
    records,gt=participants(which)
    config=read(D/'protocol.json')
    with staged(P,overlay()):
        for m in 'ABCDI':
            jobs=[(r['id'],r['key'],r['rig']) for r in records if m in variants(r)]
            if which=='p0': jobs=[(k,k,gt[k]['rig']) for k in KEYS]+jobs
            tasks=[]
            for ident,k,rig in jobs:
                s=k.split('-')[0]
                kwargs=dict(x_objects=config['inherited']['objects'][s]) if m=='I' else {}
                views=T+H if m in 'AC' else H
                tasks.append(host.cfg(s,ident,'A' if m=='I' else m,views,rig=rig,x_edits=m in 'ABC',**kwargs))
            host.jobs(E,which+'-'+m,'x-render',tasks)

def evaluate_shot(d,m):
    assert (d/'complete').exists() and not (d/'failure.txt').exists(),d
    repeat=stable(d)
    sig=[line.split(' ',1)[1] for line in (d/'atlas.txt').read_text().splitlines()]
    assert len(set(sig))==1 and all(v.split('|')[0]=='1;2;3;4;5;6;7' for v in sig[0].split('/')),d
    cam=read(d/'scene.json')['camera_ids']
    assert [v['id'] for v in cam]==(T+H if m in 'AC' else H)
    return dict(job=d.relative_to(W).as_posix(),repeat=repeat,order_sha=sha(sig[0].encode()),
                camera_sha=sha(encode(cam).encode()),receivers=digest(d/'receivers.txt'),**charge(d))

def raw(x,y):
    diff=x.astype(float)-y
    d=y.astype(float)
    a,b=(diff*diff).sum(),(d*d).sum()
    return a,b,float(np.sqrt(a/b)) if b>0 else None

def score_all(which):
    records,gt=participants(which)
    folder=packs(which)
    checks={};metrics={};grams=[];details=[];mappings=[];trans=[];initial=[]
    noise=read(R/'noise.json')['levels']['response']
    for rec in records:
        ident,k,s=rec['id'],rec['key'],rec['scene']
        perm=None
        summary={}
        for m in variants(rec):
            d=location(which,m,ident)
            ref=location('p0',m,k)
            for path in (d,ref):
                if path not in checks:
                    checks[path]=evaluate_shot(path,m)
                    if m in 'ABC': assert checks[path]['receivers']==digest(acq('C' if m=='B' else m)/(s+'-0')/'receivers.txt')
            assert checks[d]['camera_sha']==checks[ref]['camera_sha']
            f,y=frame(d,'full'),frame(ref,'full')
            if m in 'AC':
                src=frame(E/'targets'/(k+'-'+m),'full')
                rel=raw(y[:3],src)[2]
                checks[ref]['train_relative']=rel
                assert rel<=1.e-5,(k,m,rel)
            base={k0:v for k0,v in rec.items() if k0!='rig'}
            base['material']=m
            a,b,u=raw(f[-2],y[-2])
            c,h,v=raw(f[-1],y[-1])
            tr=dict(**base,V3=u,V4=v,V3_ss=a,V3_gt=b,V4_ss=c,V4_gt=h,
                    worst=max(u,v),full=digest(d/'full.rgb'),truth=digest(ref/'full.rgb'))
            summary[m]=tr['worst']
            if m=='I':
                mask=np.unpackbits(np.fromfile(host.B/(s+'.bits'),'u1')).reshape(2,-1).astype(bool)
                a,b,z=raw(f.reshape(2,-1,3)[mask],y.reshape(2,-1,3)[mask])
                tr.update(insert=z,insert_ss=a,insert_gt=b)
                summary['insert']=z
            if m in 'ABC':
                views=T+H if m in 'AC' else H
                actual,truth=data(d)[1],data(ref)[1]
                maps={}
                for j,view in enumerate(views):
                    mat0=maps[view]=mat(truth[:,j],actual[:,j])
                    grams.append(dict(id=ident,material=m,view=view,gg=compact(mat0[0]),pp=compact(mat0[1]),gp=compact(mat0[2])))
                row,lamps,perm=edit(maps,base,gt[k]['rig'],rec['rig'],noise,perm)
                details.extend(lamps)
                mappings.append(row)
                summary[m+'_edit']=row['E_geo']
                tr.update({x:row[x] for x in row if x.startswith('E_')})
                if m==rec['fit']:
                    summary.update({x:row[x] for x in row if x.startswith('E_') or x in ('d_max','strong','strong_share','physical')})
                    summary['raw']=summary[m]
            trans.append(tr)
        if 'B' in summary: summary['BC']=max(summary['B'],summary['C'])
        metrics[ident]=summary
        if rec['stage']=='S0':
            initial.append(dict(id=ident,phase=which,key=k,material=rec['fit'],pool_d_max=bottleneck(pool(s),gt[k]['rig']),
                      **{'S0_'+x:v for x,v in summary.items()}))
        print(ident,'scored',flush=True)
    paired=[]
    for r in opened(which)[0]:
        k,m=r['key'],r['material']
        st=metrics[tag(which,k,m,'S0')]
        q=dict(id=r['id'],key=k,scene=r['scene'],material=m,method=r['method'],start=r['start'],target=r['target'],
               seconds=r['cost']['seconds'],stop=r['stop'],valid=r['legal'] and r['in_budget'],
               initial_F=r['initial_F'],final_F=r['final_F'],**{'S0_'+x:v for x,v in st.items()},**metrics.get(r['id'],{}))
        q['train_better_edit_worse']=bool(q['valid'] and q['final_F']<q['initial_F'] and q['E_geo']>q['S0_E_geo'])
        paired.append(q)
    save(folder/'scored.json',dict(paired=paired,initial=initial))
    prefix='p1/' if which=='p1' else ''
    for file,t in [('response-gram',grams),('matching',mappings),('edit-errors',details),('transfer',trans),
                   ('stability',list(checks.values())),('initial',initial)]:
        out(prefix+file+'.csv',t)
    out('paired-60.csv' if which=='p0' else 'init-24.csv',paired)
    all0=read(packs('p0')/'scored.json')
    p1=paired if which=='p1' else []
    starts=all0['initial']+(initial if p1 else [])
    out('init-check.csv',starts)
    pairs,stats=comparisons(all0['paired'],p1,read(R/'noise.json')['tie'])
    out('contrasts.csv',pairs)
    out('summary.csv',stats)
    gates=decide(stats,starts,all0['paired'],p1)
    save(D/('gates-'+which+'.json'),gates)
    save(D/'gates.json',gates,False)
    print(gates)

if __name__=='__main__':
    if sys.argv[1]=='render': render('p0')
    else: score_all('p0')
