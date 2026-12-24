"""Compact, deterministic evidence and reporting. No dense render or project cache is published."""
from e40_base import *
from e39_evidence import add

def save_zip(name,files):
    # E39's writer owns a different output directory. Keep its archive immutable.
    allowed={'.txt','.csv','.json','.i32','.bits','.jsonl'}
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for k,source in sorted(files.items()):
            assert Path(k).suffix in allowed and not Path(k).is_absolute() and '..' not in Path(k).parts
            content=source.read_bytes() if isinstance(source,Path) else source
            if Path(k).suffix not in ('.bits','.i32'):
                assert b':\\' not in content and b'Users/' not in content,k
            z.writestr(zipfile.ZipInfo(k),content,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    put(D/name,stream.getvalue())
    print(name,len(files),'entries',len(stream.getbuffer()),'bytes',flush=True)

def archive(phases):
    solver={'lock.json':W/'lock.json'}
    evaluation={'rigs.json':E/'rigs.json','assets.json':OLD/'V/import.json'}
    probes={}
    for s in SCENES:
        solver['pool/'+s+'.csv']=W/'pool'/s/'stream.csv'
        evaluation['inspection/'+s+'.csv']=W/'inspect'/s/'candidates.csv'
        evaluation['masks/'+s+'.bits']=OLD/'V'/(s+'.bits')
        for v in T:
            k=f'{s}-{v}'
            with np.load(OLD/'V/geometry'/k/'surface.npz') as g:
                solver['samples/'+k+'.i32']=g['ids'].astype('<i4').tobytes()
    for which in phases:
        root=packs(which)
        add(root,solver,O,{'sealed.json','inputs.json','trace.jsonl','solution.json','result.json','draws.csv',
            'charge.csv','scene.json','slot-calibration.txt','scores.csv','first-center.csv','first-model.csv',
            'first-columns.csv','per-camera.txt','trust-trials.csv','receivers.txt'})
        for f in (root/'starts').glob('*.json'): solver[f.relative_to(O).as_posix()]=f
    if (W/'isolation.json').exists():
        for log in ('isolation.json','isolation-check.json'): solver[log]=W/log
        add(W/'invalid',solver,W,{'charge.csv','first-center.csv','first-columns.csv','result.json',
            'scene.json','per-camera.txt','draws.csv','slot-calibration.txt','trust-trials.csv','scores.csv'})
    if (W/'repair/plan.json').exists():
        for log in ('original-seal.json','plan.json','pair-check.json','deployment.json'):
            solver['repair/'+log]=W/'repair'/log
        for p in (W/'repair').glob('*.complete.json'): solver['repair/'+p.name]=p
        add(W/'repair/before/online',solver,W,{'sealed.json','inputs.json','charge.csv','first-center.csv',
            'first-columns.csv','first-model.csv','result.json','draws.csv','scene.json','per-camera.txt',
            'slot-calibration.txt','scores.csv','trust-trials.csv'})
        for sub in ('repair/before/evaluation','references'):
            add(W/sub,evaluation,W,{'scene.json','charge.csv','receivers.txt','calibration.txt','atlas.txt'})
    for sub in ['acquire-A','acquire-C','additional']:
        add(O/sub,solver,O,{'charge.csv','receivers.txt','scene.json'})
    for f in W.glob('physics-*/*/live/queries.txt'):
        solver['physics/'+f.parent.parent.name+'.txt']=f
    add(E,evaluation,E,{'scene.json','charge.csv','receivers.txt','calibration.txt','atlas.txt','failure.txt'})
    add(R,probes,R,{'scene.json','charge.csv','calibration.txt','atlas.txt','failure.txt','noise.json','capture.json',
        'dev-check.json','steps.json','first-model.csv','first-center.csv','first-columns.csv','result.json','draws.csv',
        'slot-calibration.txt','per-camera.txt','trust-trials.csv','scores.csv'})
    for p in W.rglob('binary-*.json'):
        dst=evaluation if any(p.is_relative_to(q) for q in (E,W/'repair/after/score',W/'references',W/'three')) else probes if p.is_relative_to(R) else solver
        dst['processes/'+p.relative_to(W).as_posix()]=p
    prior()
    save_zip('solver.zip',solver)
    save_zip('evaluation.zip',evaluation)
    save_zip('development.zip',probes)
    buffers=[]
    for path in sorted(W.rglob('*')):
        if path.suffix in ('.f32','.rgb') and path.is_file():
            buffers.append(dict(path=path.relative_to(W).as_posix(),bytes=path.stat().st_size,sha256=digest(path)))
    out('buffers.csv',buffers)
    from e40_costs import account
    account()
    out('job-hashes.csv',[dict(task=p.relative_to(W).as_posix(),sha256=digest(p)) for p in sorted(W.rglob('*.json'))
                          if p.with_name('binary-'+p.name).is_file()])


def prefix_bounds(r,limit):
    # Draw-level timings begin with the native solver. For an unavailable
    # checkpoint, count only completed acquisition jobs, bound any in flight.
    pre=r['prefix']
    elapsed=pre['mesh_s']+pre['cubemap_s']
    seen=0
    tasks=[(r['material'],v) for v in T]
    if r['phase']=='p1': tasks.extend(('extra',v) for v in T[1:])
    for variant,v in tasks:
        path=O/('additional' if variant=='extra' else 'acquire-'+variant)/(r['scene']+'-'+str(v))
        q=charge(path)
        if elapsed>=limit: return seen,seen
        elapsed+=q['total_s']
        if elapsed>limit: return seen,seen+int(q['images'])
        seen+=int(q['images'])
    assert seen==pre['train_cameras']
    return seen,seen

def last_accepted(r,d):
    # Descriptive only. No extra rendering, and no replacement of the sealed return.
    scores=rows(d/'scores.csv')
    trials=[q for q in rows(d/'trust-trials.csv') if q['accepted']=='1']
    at={int(t['cameras']):t for t in scores}
    last=at[12+3*int(trials[-1]['query'])] if trials else scores[0]
    if trials:
        assert np.isclose(float(last['F']),float(trials[-1]['F'])-float(trials[-1]['actual']),atol=1.e-8)
    chosen=r['checks']['300']
    best=at[chosen['images']-r['prefix']['train_cameras']]
    u,v=[np.fromstring(q['rig_xyzI'],sep=';').reshape(7,4) for q in (last,best)]
    return dict(id=r['id'],phase=r['phase'],material=r['material'],method=r['method'],
        last_cameras=last['cameras'],selected_cameras=best['cameras'],source=best['stage'],
        last_F=last['F'],selected_F=best['F'],extra_gain=1-float(best['F'])/float(last['F']) if float(last['F'])>1.e-12 else None,
        max_position_change_m=np.linalg.norm((u-v)[:,:3],axis=1).max(),
        max_intensity_change=abs(v[:,3]/u[:,3]-1).max())

def ledger(phases,starts):
    manifest=[]; trajectory=[]; comparisons=[]; models=[]; costs=[]; returned=[]
    initial=rows(D/'initial.csv')+(rows(D/'p1/initial.csv') if 'p1' in phases else [])
    for which in phases:
        folder=packs(which)
        sealed=read(folder/'sealed.json')
        results=sealed['results']
        scores=rows(D/('paired-60.csv' if which=='p0' else 'init-24.csv'))
        for row in initial:
            if row['phase']==which:
                if row['id'] in starts:
                    row.update(starts[row['id']])
                sample=next(q for q in results if q['key']==row['key'] and q['material']==row['material'])
                row['S0_seconds']=sample['prefix']['seconds']
                for q in scores:
                    if row['key']==q['key'] and row['material']==q['material']:
                        row['final_'+q['method']+'_d_max']=q['d_max']
        for r in results:
            ident=r['id']
            a,m,k=r['method'],r['material'],r['key']
            pre=r['prefix']
            co=r['cost']
            manifest.append(dict(id=ident,key=k,method=a,fit=m,phase=which,protocol=digest(D/'protocol.json'),
                start=r['start'],target=r['target'],first_frame=r['initial_frame'],returned=sha(encode(r['rig']).encode()),
                sealed=digest(folder/'sealed.json'),stop=r['stop'],legal=r['legal'],within_budget=r['in_budget'],
                reason='no_return' if not r['legal'] else 'over_budget' if not r['in_budget'] else ''))
            costs.append(dict(id=ident,phase=which,**co,**{x:pre[x] for x in ('train_cameras','acquisition_s','mesh_s','cubemap_s','selection_s','faces')},
                additional_s=pre.get('extra_s',0),prefix_s=pre['seconds'],stop=r['stop']))
            def event(label,v):
                q=v or {}
                lower=upper=q.get('images_at_cap')
                reason=''
                if not v and isinstance(label,int):
                    lower,upper=prefix_bounds(r,label)
                    reason='prefix_not_ready'
                elif not v and label=='first':
                    reason='no_step_accepted'
                trajectory.append(dict(id=ident,stage=label,available=bool(v),reason=reason,
                    images_at_cap_lower=lower,images_at_cap_upper=upper,source=q.get('stage'),seconds=q.get('seconds'),
                    images=q.get('images'),images_at_cap=q.get('images_at_cap'),F=q.get('F'),rig=encode(q['rig']) if v else '',
                    actual=q.get('trial',{}).get('actual'),prediction=q.get('trial',{}).get('prediction')))
            event('S0',r['S0'])
            event('first',r['first'])
            for t in [60,120,300]: event(t,r['checks'][str(t)])
            if a=='AL7': continue
            d=folder/'solve'/ident
            returned.append(last_accepted(r,d))
            v=(d/'first-model.csv').read_text().splitlines()
            check=next(t for t in sealed['checks'] if t['key']==k and t['material']==m)
            for i,(h,st,col) in enumerate(zip(v[3].split(';'),v[4].split(';'),(d/'first-columns.csv').read_text().splitlines(),strict=True)):
                models.append(dict(id=ident,lamp=i//4+1,axis=['x','y','z','logI'][i%4],step=h,stencil=st,blocked=int(st)==0,
                    type='Hard' if i%4==3 or a=='H1' else 'Off',column_sha=col,first_J=r['J'],**check))
            if a=='C3':
                b=next(v for v in results if v['key']==k and v['material']==m and v['method']=='H1')
                common=min(co['images'],b['cost']['images'])
                pair=dict(phase=which,key=k,material=m,images=common)
                for q in (r,b):
                    sc=rows(folder/'solve'/q['id']/'scores.csv')
                    observed=[x for x in sc if int(x['cameras'])+pre['train_cameras']<=common]
                    best=min(observed,key=lambda x:float(x['F']))
                    pair[q['method']]=float(best['F'])
                    pair[q['method']+'_incumbent_image']=int(best['cameras'])+pre['train_cameras']
                comparisons.append(pair)
    for name,arr in [('manifest',manifest),('trajectory',trajectory),('cost',costs),('jacobian',models),
                     ('same-query',comparisons),('init-check',initial),('returned',returned)]:
        out(name+'.csv',arr)

def index():
    src=sorted((ROOT/'mvp').glob('*e40*.py'))+[ROOT/'mvp/Resume-E40.ps1']
    out('source-index.csv',[dict(path=p.relative_to(ROOT).as_posix(),sha256_lf=sha(p.read_bytes().replace(b'\r\n',b'\n'))) for p in src])
    put(D/'hashes.txt',''.join(digest(p)+'  '+p.relative_to(D).as_posix()+'\n' for p in sorted(D.rglob('*'))
                    if p.is_file() and p.name!='hashes.txt').encode())


def audit_replacements():
    """Include rejected repeatability measurements alongside the official costs."""
    attempts=[]
    def model(path):
        return np.fromfile(path/'J.f32','<f4').reshape(28,-1)[3::4].astype(float)
    for phase,root in [('original',W/'invalid'),('isolated',W/'repair/before/online/p0/solve'),
                       ('sealed',O/'p0/solve')]:
        if not root.is_dir(): continue
        for p in sorted(root.glob('p0-alchemist-*-C-C3')):
            q=p.with_name(p.name[:-2]+'H1')
            a,b=[np.fromfile(d/'center.rgb','<f4').astype(float) for d in (p,q)]
            j,k=model(p),model(q)
            fc=[(d/'first-center.csv').read_text().splitlines() for d in (p,q)]
            attempts.append(dict(phase=phase,key=p.name[3:-5],frame_C3=fc[0][1],frame_H1=fc[1][1],
                F_C3=fc[0][2],F_H1=fc[1][2],coordinate_match=fc[0][0]==fc[1][0],
                same_material=digest(p/'receivers.txt')==digest(q/'receivers.txt'),
                center_relative=np.linalg.norm(a-b)/np.linalg.norm(b),center_peak=np.max(abs(a-b)),
                intensity_column_relative=np.linalg.norm(j-k)/np.linalg.norm(k),
                native_seconds=charge(p)['total_s']+charge(q)['total_s'],
                native_images=int(charge(p)['images']+charge(q)['images'])))
    if attempts: out('isolation.csv',attempts)
    if not (W/'repair/plan.json').is_file(): return
    gaps=[]
    for k in KEYS:
        if not k.startswith('alchemist-'): continue
        file=k+'-C-3.rgb'
        a,b=[np.fromfile(root/'targets'/file,'<f4').reshape(3,-1,3) for root in
             (W/'repair/before/online/p0',O/'p0')]
        for n,v in enumerate(T):
            ids=np.load(OLD/'V/geometry'/f'alchemist-{v}'/'surface.npz')['ids']
            for i in np.flatnonzero((a[n,ids]!=b[n,ids]).any(1)):
                pix=ids[i]
                gaps.append(dict(key=k,view=v,sample=i,pixel=pix,row_top=255-pix//448,col=pix%448,
                                 previous=encode(a[n,pix]),sealed=encode(b[n,pix]),
                                 relative_to_old_norm=np.linalg.norm(b[n,pix]-a[n,pix])/max(np.linalg.norm(a[n,pix]),1.e-12)))
    if gaps: out('changed-samples.csv',gaps)

def finish():
    from e40_examples import examples
    phases=['p0']+(['p1'] if read(D/'gates.json')['trigger'] else [])
    starts={}
    if 'p1' in phases:
        from e40_transfer import supplement,four_cells
        starts=supplement()
    ledger(phases,starts)
    if starts: four_cells(starts)
    audit_replacements()
    examples()
    from e40_diagnostics import measure
    measure()
    archive(phases)
    from e40_tables import tables
    tables()
    from e40_plot import comparison_map
    comparison_map()
    index()

if __name__=='__main__':
    if sys.argv[-1]=='index': index()
    else: finish()
