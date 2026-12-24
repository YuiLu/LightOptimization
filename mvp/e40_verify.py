"""Rebuild scores from raw inner products and decisions from per-GT records. Python + NumPy + SciPy."""
from e40_base import *
from e39_metrics import unpack
from itertools import permutations
from scipy.optimize import linear_sum_assignment
from e40_metrics import comparisons,decide

# Independent enumeration, including geometry and physical recovery. Do not call the
# scoring implementation or its bottleneck matcher when rebuilding lamp scores.
ORDER=np.array(list(permutations(range(7))))
I=np.arange(7)

def vector(rig):
    return np.array([[q['p'][k] for k in 'xyz']+[q['intensity']] for q in rig],'<f4').astype(float)

def bottleneck(points,gt):
    dist=np.linalg.norm(vector(gt)[:,None,:3]-points[None],axis=2)
    limits=np.unique(dist)
    lo,hi=0,len(limits)-1
    while lo<hi:
        mid=(lo+hi)//2
        miss=dist>limits[mid]
        if miss[linear_sum_assignment(miss.astype(int))].any(): lo=mid+1
        else: hi=mid
    return limits[lo]

def independently_score(maps,gt,rig,noise,train=None):
    a,b=vector(gt),vector(rig)
    dist=np.linalg.norm(a[:,None,:3]-b[None,:,:3],axis=2)
    rel=abs(b[None,:,3]-a[:,None,3])/a[:,None,3]
    physical=int(((dist*100<=5)&(rel<=.05))[I,ORDER].sum(axis=1).max())
    max_d=dist[I,ORDER].max(axis=1)
    winners=ORDER[max_d==max_d.min()]
    geo=winners[dist[I,winners].sum(axis=1).argmin()]
    def cost(matrix):
        u,v,w=matrix
        return (u.diagonal()[:,None]+v.diagonal()[None,:]-2*w).clip(min=0)
    def argmin(x):
        return ORDER[np.argmin(x[I,ORDER].sum(axis=1))]
    def code(p):
        return ';'.join(map(str,p+1))
    if train is None:
        train=argmin(cost(sum(maps[v] for v in T)))
    u,v,w=maps[3]+maps[4]
    assert np.allclose(u,u.T) and np.allclose(v,v.T)
    g=u.diagonal()
    p=v.diagonal()
    peak=int(np.argmax(g))
    diff=cost((u,v,w))
    best=argmin(diff)
    # Explicit residual of a nonnegative least-squares fit for each candidate pair.
    amps=w.clip(min=0)/np.where(p>0,p,np.inf)[None,:]
    residual=(g[:,None]+amps*(amps*p[None,:]-2*w)).clip(min=0)
    scaled=argmin(residual)
    mask=I!=peak
    num=diff[I,geo]
    def error(x,y):
        return float(np.sqrt(np.sum(x)/np.sum(y))) if np.sum(y)>18*noise**2*np.size(y) else None
    values=dict(geo=code(geo),train=code(train),best=code(best),scaled=code(scaled),multipliers=encode(amps[I,scaled]),
        strong=peak+1,strong_share=g[peak]/g.sum() if g.sum() else None,physical=physical,d_max=max_d.min(),
        E_geo=error(num,g),E_rest=error(num[mask],g[mask]),E_strong=error(num[peak],g[peak]),
        E_train=error(diff[I,train],g),E_best=error(diff[I,best],g),E_scale=error(residual[I,scaled],g))
    if values['E_geo'] is not None:
        assert values['E_scale']<=values['E_best']+1.e-7
        assert values['E_best']<=min(values['E_geo'],values['E_train'])+1.e-7
    lamps=[]
    for i,j in enumerate(geo):
        ratio=error(num[i],g[i])
        lamps.append(dict(lamp=i+1,slot=j+1,position_cm=100*dist[i,j],intensity_relative=rel[i,j],
            numerator=num[i],denominator=g[i],absolute=np.sqrt(num[i]),relative=ratio,
            low_signal=ratio is None,strongest=i==peak))
    return values,lamps,train


def same(a,b):
    if b is None: return a in ('',None)
    if isinstance(b,(float,int,np.number)) and not isinstance(b,(bool,np.bool_)):
        return np.isclose(float(a),b,atol=1.e-10,rtol=1.e-8)
    return str(a)==str(b)

def check(record,values):
    for k,v in values.items():
        assert same(record[k],v),(record.get('id'),k,record[k],v)

def audit():
    prior()
    files={}
    for line in (D/'hashes.txt').read_text(encoding='utf8').splitlines():
        h,k=line.split('  ',1)
        assert (D/k).resolve().is_relative_to(D) and digest(D/k)==h,k
        files[k]=h
    assert len(files)==len([p for p in D.rglob('*') if p.is_file()])-1
    spec=read(D/'protocol.json')
    assert (spec['baseline'],spec['spec_sha256'],spec['e39'])==(SOURCE,SPEC,digest(PREV/'protocol.json'))
    for f in rows(D/'source-index.csv'):
        h=sha((ROOT/f['path']).read_bytes().replace(b'\r\n',b'\n'))
        assert h==f['sha256_lf']==spec['sources'].get(Path(f['path']).name,h)
    tests=rows(D/'frame-recheck.csv')
    assert len({q['group'] for q in tests if q['kind']=='test'})==48
    assert all(q['order_ok']==q['camera_ok']==q['numeric_pass']=='True' for q in tests if q['warm']==q['calibrate']=='1')
    proposals=rows(D/'step-scale.csv')
    assert len(proposals)==48
    for q in proposals:
        if q['legal']=='True':
            g=float(q['F_before'])-float(q['F_after'])
            assert same(q['gain'],g) and (q['accepted']=='True')==(g>3.e-12)
            if float(q['prediction'])>3.e-12: assert same(q['rho'],g/float(q['prediction']))
    print('Verified',len(files),'artifacts, frame factorial and local step outcomes')


def audit_repeats(z,ev):
    first=D/'seal-p0-original.json'
    if not first.exists(): return
    before=z.read('repair/before/online/p0/sealed.json')
    assert sha(before)==read(first)['sha256']
    baseline={v['id']:v for v in json.loads(before)['results']}
    plan=json.loads(z.read('repair/plan.json'))
    assert plan['file']==digest(D/'reference-recheck.csv')
    assert plan['protocol']==digest(D/'protocol.json')
    new=json.loads(z.read('p0/sealed.json'))
    assert json.loads(before)['utc']<plan['utc']<new['utc']
    assert len(plan['tasks'])==8
    stored={x['path']:x['sha256'] for x in rows(D/'buffers.csv')}
    for v in new['results']:
        r=baseline[v['id']]
        if v['id'] in plan['tasks']:
            assert r['scene']=='alchemist' and r['material']=='C'
            assert v['target']!=r['target']
            # Residual finite differences use the re-captured training target.
            # Check both Jacobians against their own receipts.
            for group,record in [('',v),('repair/before/',r)]:
                assert stored[group+'online/p0/solve/'+v['id']+'/J.f32']==record['J']
            for key in ('start','S0','prefix','initial_frame'):
                assert v[key]==r[key],(key,v['id'])
        else:
            assert v==r
    counts=rows(D/'reference-recheck.csv')
    assert len(counts)==12
    assert all(float(t['cold_3_vs_cold_5'])==0 for t in counts)
    assert all(int(t['changed_display_channels'])==0 for t in counts if t['view']=='0')
    audit=rows(D/'isolation.csv')
    assert all(float(t['center_relative'])==float(t['intensity_column_relative'])==0
               for t in audit if t['phase'] in ('isolated','sealed'))
    print('Verified whole-block reseal and 52 unchanged returns')

def audit_trajectory(z,entries,phase):
    costs={r['id']:r for r in rows(D/'cost.csv')}
    checkpoints={(r['id'],r['stage']):r for r in rows(D/'trajectory.csv')}
    for r in entries:
        ident=r['id']
        check(costs[ident],r['cost'])
        assert costs[ident]['stop']==r['stop']
        for cap in ('60','120','300'):
            q=checkpoints[ident,cap]
            v=r['checks'][cap]
            assert (q['available']=='True')==(v is not None)
            if v:
                assert json.loads(q['rig'])==v['rig']
                check(q,{k:v[k] for k in ('seconds','images','images_at_cap','F')})
        event=checkpoints[ident,'first']
        assert (event['available']=='True')==(r['first'] is not None)
        if r['first']:
            assert json.loads(event['rig'])==r['first']['rig']
        if r['method']=='AL7': continue
        d=phase+'/solve/'+ident+'/'
        draws=list(csv.DictReader(io.StringIO(z.read(d+'draws.csv').decode('utf-8-sig'))))
        probes=[row for row in draws if row['stage']=='lm_xyz_off']
        assert bool(probes)==(r['method']=='C3')
        assert all(row['shadow']=='None' for row in probes)
        assert all(row['shadow']=='Hard' for row in draws if row['stage'].startswith('lm_fd'))
        assert sum(int(row['group_cameras']) for row in draws)==r['cost']['images']-r['prefix']['train_cameras']
        scores=list(csv.DictReader(io.StringIO(z.read(d+'scores.csv').decode('utf-8-sig'))))
        shadows={int(t['cameras']):t['shadow'] for t in draws}
        assert all(shadows[int(q['cameras'])]=='Hard' for q in scores)
        for cap,v in r['checks'].items():
            ok=[t for t in scores if float(t['elapsed_s'])+r['prefix']['seconds']<=int(cap)]
            if ok: assert same(v['F'],min(float(t['F']) for t in ok))

def audit_four_cells(z,gt,config,p0,p1):
    subset={q['id']:q for q in p0+p1 if not q['id'].endswith('AL7') and '-A-' in q['id']}
    assert len(subset)==48
    records={r['id']:r for phase in ('p0','p1') for r in json.loads(z.read(phase+'/sealed.json'))['results']}
    starts={tag(r['phase'],r['key'],'A','S0'):r for r in records.values() if r['material']=='A' and r['method']=='C3'}
    assert len(starts)==24
    hashes={r['path']:r['sha256'] for r in rows(D/'buffers.csv')}
    matches={}
    for folder in (D,D/'p1'):
        for r in rows(folder/'matching.csv'):
            if r['id'] in starts:
                assert r['material']=='A'
                matches[r['id']]=np.array(list(map(int,r['train'].split(';'))))-1
    for k in KEYS:
        x,y=[starts[tag(phase,k,'A','S0')] for phase in ('p0','p1')]
        assert x['target']==y['target']
        assert x['prefix']['train_cameras']+2*(256+3)==y['prefix']['train_cameras']
        start=json.loads(z.read('p1/starts/'+k+'-A.json'))
        s=k.split('-')[0]
        assert start['columns']==[hashes['online/'+('additional' if v else 'acquire-A')+'/'+s+'-'+str(v)+'/columns.f32'] for v in T]
        assert len({q['index'] for q in start['history']})==7
    grams={}
    for r in rows(D/'s0/response-gram.csv'):
        grams.setdefault((r['id'],r['material']),{})[int(r['view'])]=unpack(r)
    assert len(grams)==48
    lamps=iter(rows(D/'s0/edit-errors.csv'))
    for r in rows(D/'s0/matching.csv'):
        idx,m=r['id'],r['material']
        a,b,_=independently_score(grams[idx,m],gt[r['key']]['rig'],starts[idx]['S0']['rig'],
                                   config['noise']['levels']['response'],matches[idx])
        check(r,a)
        for t in b: check(next(lamps),dict(t,id=idx,material=m))
    assert next(lamps,None) is None
    extra={i:{} for i in starts}
    for row in rows(D/'s0/transfer.csv'):
        key,m=row['id'],row['material']
        assert row['full']==hashes[row['job']+'/full.rgb']
        assert row['truth']==hashes['evaluation/p0-'+m+'/'+row['key']+'/full.rgb']
        ss=lambda x:float(row[x+'_ss'])/float(row[x+'_gt'])
        v3,v4=np.sqrt([ss('V3'),ss('V4')])
        check(row,dict(V3=v3,V4=v4,worst=max(v3,v4)))
        if m=='I':
            extra[key]['S0_insert']=np.sqrt(ss('insert'))
            check(row,dict(insert=extra[key]['S0_insert']))
        else: extra[key]['S0_'+m]=max(v3,v4)
    for q in extra.values(): q['S0_BC']=max(q['S0_B'],q['S0_C'])
    for r in rows(D/'init-check.csv'):
        if r['id'] in starts: check(r,extra[r['id']])
    metrics=('d_max','E_geo','E_rest','raw','BC','insert','seconds')
    cells=rows(D/'four-cells.csv')
    assert len(cells)==48 and {r['id'] for r in cells}==set(subset)
    for r in cells:
        ref=subset[r['id']]
        ref=dict(ref,S0_seconds=records[r['id']]['prefix']['seconds'],**extra[tag(r['phase'],r['key'],'A','S0')])
        check(r,{p+v:ref[p+v] for p in ('S0_','') for v in metrics})
    by={(r['phase'],r['method'],r['key']):r for r in cells}
    changes=rows(D/'four-cell-deltas.csv')
    assert len(changes)==336
    for r in changes:
        x,y=[float(by[p,r['method'],r['key']][r['metric']]) for p in ('p0','p1')]
        tol=config['noise']['tie']
        check(r,dict(V0=x,joint=y,gain=1-y/x if x>tol else None,delta=y-x,win=y<x-tol,tie=abs(x-y)<=tol))
    print('Recomputed S0 transfers and all 48 cells of the initialization study')

def audit_examples():
    pool=rows(D/'counterexample-candidates.csv')
    for example in rows(D/'counterexamples.csv'):
        options=[r for r in pool if r['category']==example['category']]
        assert len(options)==int(example['count'])
        if options:
            chosen=min(options,key=lambda q:(-float(q['delta_bad']),q['test'],q['reference'],q['material']))
            check(example,chosen)
            assert (D/example['example']).is_file()
    print('Counterexample extrema confirmed')

def verify():
    audit()
    config=read(D/'protocol.json')
    with zipfile.ZipFile(D/'solver.zip') as z,zipfile.ZipFile(D/'evaluation.zip') as ev:
        assert z.testzip() is None and ev.testzip() is None
        audit_repeats(z,ev)
        lock=json.loads(z.read('lock.json'))
        assert lock['digest']==digest(D/'protocol.json')
        assert sha(ev.read('rigs.json'))==config['gt_hash']
        gt=json.loads(ev.read('rigs.json'))
        assert len(gt)==12
        for s in SCENES:
            assert sha(z.read('pool/'+s+'.csv'))==config['pool'][s]
            assert sha(ev.read('masks/'+s+'.bits'))==config['inherited']['views'][s]['mask']
            for v in T:
                name=s+'-'+str(v)
                assert sha(z.read('samples/'+name+'.i32'))==config['inherited']['views'][name]['samples_sha']
        pools={s:np.asarray([[r[k] for k in 'xyz'] for r in csv.DictReader(io.StringIO(z.read('pool/'+s+'.csv').decode('utf-8-sig')))],'<f4') for s in SCENES}
        manifest={q['id']:q for q in rows(D/'manifest.csv')}
        def rebuild(phase):
            prefix='' if phase=='p0' else 'p1/'
            seal=z.read(phase+'/sealed.json')
            assert sha(seal)==read(D/('seal-'+phase+'.json'))['sha256']
            ledger=json.loads(seal)
            assert ledger['utc']>lock['utc']
            records=ledger['results']
            audit_trajectory(z,records,phase)
            assert len(records)==(60 if not prefix else 24)
            assert sum(r['cost']['seconds'] for r in records)<=config[phase+'_limit_s']
            rigs={}
            for r in records:
                k,m,a=r['key'],r['material'],r['method']
                ident=r['id']
                assert tag(phase,k,m,a)==ident
                b=k+'-'+m
                start=z.read(phase+'/starts/'+b+'.json')
                assert sha(start)==r['start'] and r['S0']['rig']==json.loads(start)['rig']
                rigs[ident]=r['rig']
                rigs[tag(phase,k,m,'S0')]=r['S0']['rig']
                check(manifest[ident],dict(start=r['start'],target=r['target'],returned=sha(encode(r['rig']).encode()),stop=r['stop']))
                assert all(not v or v['seconds']<=int(cap) for cap,v in r['checks'].items())
                assert r['checks']['300']['rig']==r['rig']
                if a!='AL7':
                    path=phase+'/solve/'+ident+'/'
                    raw=json.loads(z.read(path+'result.json'))
                    assert raw['method']==a and raw['target_hash']==r['target']
                    assert raw['total_cameras']+r['prefix']['train_cameras']==r['cost']['images']
                    models=z.read(path+'first-model.csv').decode().splitlines()
                    assert len(models[3].split(';'))==28
                    assert z.read(path+'first-center.csv').decode().splitlines()[1]==r['initial_frame']
                    if a=='H1':
                        ref=next(v for v in records if v['id']==tag(phase,k,m,'C3'))
                        assert all(r[v]==ref[v] for v in ['start','target','initial_frame','prefix'])
                else:
                    rec=json.loads(z.read(phase+'/estimates/'+b+'-AL7-3/solution.json'))
                    assert rec['target_sha']==r['target']
            grams={}
            for r in rows(D/prefix/'response-gram.csv'):
                grams.setdefault((r['id'],r['material']),{})[int(r['view'])]=unpack(r)
            perm={}; scores={}; lights=iter(rows(D/prefix/'edit-errors.csv'))
            for r in rows(D/prefix/'matching.csv'):
                idx,m,k=r['id'],r['material'],r['key']
                maps=grams[idx,m]
                result,lamps,perm[idx]=independently_score(maps,gt[k]['rig'],rigs[idx],config['noise']['levels']['response'],perm.get(idx))
                check(r,result)
                for t in lamps: check(next(lights),dict(t,id=idx,material=m))
                if r['fit']==m: scores[idx]={q:v for q,v in result.items() if q.startswith('E_') or q in ('d_max','physical')}
                scores[idx][m+'_edit']=result['E_geo']
            assert next(lights,None) is None
            for r in rows(D/prefix/'transfer.csv'):
                v=[np.sqrt(float(r[k+'_ss'])/float(r[k+'_gt'])) for k in ['V3','V4']]
                check(r,dict(V3=v[0],V4=v[1],worst=max(v)))
                sc=scores[r['id']]
                sc[r['material']]=max(v)
                if r['material']==r['fit']: sc['raw']=max(v)
                if r['material']=='I':
                    sc['insert']=np.sqrt(float(r['insert_ss'])/float(r['insert_gt']))
                    sc['BC']=max(sc['B'],sc['C'])
            initial=[]
            for r in rows(D/prefix/'initial.csv'):
                k=r['key']
                item=dict(phase=phase,key=k,material=r['material'],pool_d_max=bottleneck(pools[k.split('-')[0]],gt[k]['rig']),
                          S0_d_max=scores[r['id']]['d_max'])
                check(r,item)
                initial.append(item)
            paired=[]
            for q,r in zip(rows(D/('init-24.csv' if prefix else 'paired-60.csv')),records,strict=True):
                before=scores[tag(phase,r['key'],r['material'],'S0')]
                item=dict(id=r['id'],seconds=r['cost']['seconds'],valid=r['legal'] and r['in_budget'],
                    **scores[r['id']],**{'S0_'+k:v for k,v in before.items()})
                check(q,dict(item,initial_F=r['initial_F'],final_F=r['final_F'],
                    train_better_edit_worse=bool(item['valid'] and r['final_F']<r['initial_F'] and item['E_geo']>item['S0_E_geo'])))
                paired.append(item)
            print(phase,len(paired),'solver returns and',len(grams),'edit conditions verified')
            return paired,initial
        p0,init=rebuild('p0')
        _,stats=comparisons(p0,[],config['noise']['tie'])
        gate=decide(stats,init,p0,[])
        assert gate==read(D/'gates-p0.json')
        p1,extra=rebuild('p1') if gate['trigger'] else ([],[])
        if p1: audit_four_cells(z,gt,config,p0,p1)
        audit_examples()
        pairs,stats=comparisons(p0,p1,config['noise']['tie'])
        assert decide(stats,init+extra,p0,p1)==read(D/'gates.json')
        for name,data in [('summary',stats),('contrasts',pairs)]:
            for a,b in zip(rows(D/(name+'.csv')),data,strict=True): check(a,b)
        print('Per-GT contrasts, scene exclusions, trigger and decision reproduced')

if __name__=='__main__': verify()
