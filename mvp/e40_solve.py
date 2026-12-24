"""Three-view display LM. No held-out render may be opened by an optimizer."""
from e40_base import *
import e39_solve as old
import e39_host as host
from blackbox_e38_o_x_host import P,EXP,ADAPTER,run_jobs,staged,vec
from blackbox_e38_o_inputs import pose
import blackbox_e38_o_x as x
import torch
import e38_x_search as search

def overlay():
    src=host.overlay()
    a=src[ADAPTER].decode()
    # Capture the sampled first model without setting the one-iteration audit flag.
    before='if (arm.Task.audit) {\n                            using var stream = File.Create(Path.Combine(arm.Output,"J.f32"));'
    assert a.count(before)==1
    a=a.replace(before,before.replace('if (arm.Task.audit)','if (NativeExperimentRendering.XChannels!=null)'))
    a=a.replace('var packed = Pack(col);','var packed = Pack(NativeExperimentRendering.XChannels.Select(i=>col[i]).ToArray());')
    a=a.replace('if (arm.Task.audit) File.WriteAllBytes','if (NativeExperimentRendering.XChannels!=null) File.WriteAllBytes')
    src[ADAPTER]=a.encode()
    code=src[EXP].decode()
    for before,after in [
        ('private static int XMaterials(', 'private static System.Text.StringBuilder receiverList;\n            private static int XMaterials('),
        ('if (variant == "A") return 0;', 'receiverList=new System.Text.StringBuilder(); if (variant == "A") return 0;'),
        ('++changed; } rend.sharedMaterials=slots;', r'receiverList.AppendLine(i+" "+slot+" "+XName(rend.transform)); ++changed; } rend.sharedMaterials=slots;'),
        ('using var ledger=new StreamWriter(Path.Combine(dir,"charge.csv"));',
         'File.WriteAllText(Path.Combine(dir,"receivers.txt"),receiverList.ToString()); using var ledger=new StreamWriter(Path.Combine(dir,"charge.csv"));')]:
        assert code.count(before)==1,before
        code=code.replace(before,after)
    code=code.replace('Render(rig,"full");','Render(rig,"full"); Render(rig,"repeat");')
    src[EXP]=code.encode()
    return src

def pool(s):
    r=rows(W/'pool'/s/'stream.csv')
    assert len(r)==256 and all(x['source']=='free' and int(x['index'])==i for i,x in enumerate(r))
    return np.asarray([[l[k] for k in 'xyz'] for l in r],'<f4')

def setup():
    old.configure()
    old.pool=x.pool=pool

def acq(m):
    return O/('acquire-'+m)

def paired_checks(d1,d2):
    a,b=[(d/'first-center.csv').read_text().splitlines() for d in [d1,d2]]
    assert a==b and a[1]==digest(d1/'center.rgb')==digest(d2/'center.rgb')
    assert digest(d1/'receivers.txt')==digest(d2/'receivers.txt')
    masks=[]; cols=[]
    for m,d in zip(('C3','H1'),(d1,d2)):
        first=(d/'first-model.csv').read_text().splitlines()
        tr=rows(d/'draws.csv')
        assert read(d/'result.json')['method']==m
        which=[r for r in tr if r['stage']=='lm_xyz_off']
        assert bool(which)==(m=='C3') and all(v['shadow']=='None' for v in which)
        assert all(v['shadow']=='Hard' for v in tr if v['stage'].startswith('lm_fd'))
        masks.append(first[3:6])
        j=np.fromfile(d/'J.f32','<f4').reshape(28,-1)
        assert j.shape==(28,90000) and np.isfinite(j).all()
        assert np.allclose(j.astype(float)@j.astype(float).T,np.fromstring(first[0],sep=';').reshape(28,28),rtol=1e-5,atol=1e-8)
        cols.append(j)
    assert masks[0]==masks[1]
    delta=np.linalg.norm((cols[0][3::4]-cols[1][3::4]).astype(float))
    assert delta<=1.e-5*max(1.e-12,np.linalg.norm(cols[0][3::4]))
    assert not np.array_equal(*cols)
    return dict(center=a[1],loss=float(a[2]),intensity_gap=delta,xyz_gap=np.linalg.norm(cols[0]-cols[1]))

def development():
    folder=R/'dev'
    key='inside-spread'
    target=OLD/'V/online/targets'/(key+'-3.rgb')
    with zipfile.ZipFile(PREV/'solver.zip') as z:
        start=json.loads(z.read('starts/'+key+'.json'))
        case=key+'-3'
        check=next(v for v in json.loads(z.read('sealed.json'))['results'] if v['id']==key+'-O7-3')
    assert digest(target)==check['target_sha']
    put(folder/'targets'/(case+'.rgb'),target.read_bytes(),True)
    tasks=[lm_task('inside',method,'A',method,case,start,folder,0.,True) for method in ('C3','H1')]
    d=run_jobs(folder,'pair','x-lm',tasks)
    save(R/'dev-check.json',paired_checks(d/'C3',d/'H1'))

def lm_task(scene,name,material,method,case,start,folder,prefix,dev=False):
    assert method in ('C3','H1') and material in 'AC' and prefix<298
    samples=np.concatenate([g['ids']+i*N for i,g in enumerate(x.geometries(scene,T))])
    return host.cfg(scene,name,material,T,x_samples=samples.tolist(),rig=start['rig'],case_id=case,
            target_hash=digest(folder/'targets'/(case+'.rgb')),audit=dev,method=method,
            fixed_scale=1.,e36_lm_limit=299.5-prefix)

def prepare():
    prior()
    assert read(R/'noise.json')['calibrated_stable']
    spec=read(PREV/'protocol.json')
    assert spec['assets']==digest(host.B/'import.json')
    for rel,h in read(host.B/'import.json').items():
        assert digest(P/rel)==h
    for s in SCENES:
        for v,g in zip(T,x.geometries(s,T)):
            assert sha(g['ids'].astype('<i4').tobytes())==spec['views'][f'{s}-{v}']['samples_sha']
        assert digest(host.B/(s+'.bits'))==spec['views'][s]['mask']
    with staged(P,overlay()):
        development()
        tasks=[]
        for s in SCENES:
            _,lo,hi,*_=host.PROFILES[s]
            p=np.random.default_rng([40,SCENES.index(s),11]).uniform(lo,hi,(4096,3)).astype('<f4')
            tasks.append(host.cfg(s,s,views=T+H,x_pos=list(map(vec,p))))
        host.jobs(W,'inspect','audit39',tasks)
        host.jobs(W,'pool','e38-check',[host.cfg(s,s,method='stream',seed=4001,pool_size=256) for s in SCENES])
        for m in 'AC':
            host.jobs(O,'acquire-'+m,'x-basis',[x.basis_task(s,v,m) for s in SCENES for v in T])
        for s in SCENES:
            for m in 'AC':
                src=acq(m)/(s+'-0')
                assert (src/'columns.f32').stat().st_size==256*30000*4
                assert bool((src/'receivers.txt').read_bytes())==(m=='C')
                print(s,m,x.prefix(s,3,acq(m))['seconds'],flush=True)
            assert digest(acq('A')/(s+'-0')/'columns.f32')!=digest(acq('C')/(s+'-0')/'columns.f32')

def generate():
    with zipfile.ZipFile(PREV/'evaluation.zip') as z:
        used=[v['rig'] for v in json.loads(z.read('rigs.json')).values()]
    rigs={}
    for s in SCENES:
        task=next(t for t in read(W/'inspect.json')['tasks'] if t['id']==s)
        p=np.float32([[v[k] for k in 'xyz'] for v in task['x_pos']])
        audit=rows(W/'inspect'/s/'candidates.csv')
        assert len(audit)==len(p)==4096
        for j,c in enumerate(CLASSES):
            ids=[]; rejected=[]
            for i in np.random.default_rng([40,SCENES.index(s),j,71]).permutation(len(p)).tolist():
                reason=''
                if audit[i]['free']!='1': reason='collider'
                elif j==3 and not ids and audit[i]['occluded']!='1': reason='visible'
                elif ids:
                    sep=min(np.linalg.norm(p[i]-p[t]) for t in ids)
                    if j==1 and len(ids)==1:
                        if not (.15<=sep<=.52): reason='overlap_distance'
                    elif sep<(1.35 if j==0 else .7): reason='separation'
                if not reason and len(ids)==6:
                    intensity=[.12,.25,.5,1,2,4,7.] if j==2 else [1.8,1.8,1.4,2.3,1.9,1.35,2.25]
                    rig=pose(np.column_stack([p[ids+[i]],intensity]))
                    if rig in used: reason='duplicate'
                if reason: rejected.append([i,reason])
                else: ids.append(i)
                if len(ids)==7: break
            assert len(ids)==7
            used.append(rig)
            rigs[s+'-'+c]=dict(rig=rig,indices=ids,rejected=rejected)
    return rigs

def sources():
    return {f.name:sha(f.read_bytes().replace(b'\r\n',b'\n')) for f in sorted((ROOT/'mvp').glob('e40_*.py'))
            if f.stem in ['e40_base','e40_solve','e40_cold','e40_checks','e40_seal','e40_eval','e40_follow','e40_metrics']}

def lock():
    rigs=generate()
    save(E/'rigs.json',rigs)
    oldspec=read(PREV/'protocol.json')
    ac={}
    for s in SCENES:
        for m in 'AC':
            for v in T:
                d=acq(m)/f'{s}-{v}'
                ac[d.relative_to(W).as_posix()]={f.name:digest(f) for f in d.iterdir() if f.suffix in ['.f32','.txt','.csv']}
    spec=dict(baseline=SOURCE,spec_sha256=SPEC,e39=digest(PREV/'protocol.json'),sources=sources(),
         overlay={k:sha(v) for k,v in overlay().items()},gt_hash=digest(E/'rigs.json'),acquisition=ac,
         pool={s:digest(W/'pool'/s/'stream.csv') for s in SCENES},keys=KEYS,scenes=SCENES,classes=CLASSES,
         seeds=['PCG64(40,scene,11)','PCG64(40,scene,class,71)','FreeSequence 4001'],order=list(order('p0')),
         inherited={k:oldspec[k] for k in ['assets','profiles','views','objects','exposure','held']},views=T,
         runtime='Unity 2022.3.62f3c1 URP 14.0.12 Forward+ D3D11 448x256 Hard 7 white Point 9m',
         materials='E39 sorted even opaque Lit receivers. C .88 smoothness .35 metallic. B base times (.58,.8,1). D neutral.',
         noise=read(R/'noise.json'),frame_tolerance=1.e-5,low_signal_multiplier=3,
         primary='C/C H1 vs C3',selector='A or C separately V0. P1 uses A V0,T1,T2.',
         checkpoints='Native minimum training error at each limit, including legal difference probes. AL7 minimum measured proxy error. No extra restarts.',
         budget_s=300,checks=[60,120,300],p0_limit_s=18000,p1_limit_s=7200,
         severe=[.25,.005],high=dict(complete=12,wins=9,per_scene=2,median=.15,rest=0,severe=0),
         expand=dict(wins=8,median=.1,BC=0,insert=0,severe=0),trigger=dict(count=8,ratio=2),
         p1=dict(primary='C3',dmax=.2,wins=8,median=.15,severe=0),
         counterexamples='H1 vs C3 and AL7 vs either native method in common editable environments. Largest absolute adverse delta, then ID. Use worst raw camera and largest squared-error lamp of relevant subset.',
         p1_order=list(order('p1')),default='E31')
    save(D/'protocol.json',spec)
    if not (W/'lock.json').exists(): save(W/'lock.json',dict(utc=now(),digest=digest(D/'protocol.json')))

def confirm():
    assert read(W/'lock.json')['digest']==digest(D/'protocol.json')
    spec=read(D/'protocol.json')
    for f,h in spec['sources'].items(): assert sources()[f]==h,f
    assert spec['overlay']=={k:sha(v) for k,v in overlay().items()}
    for k,entries in spec['acquisition'].items():
        for file,h in entries.items(): assert digest(W/k/file)==h
    for s,h in spec['pool'].items(): assert digest(W/'pool'/s/'stream.csv')==h

def stable(d):
    first=x.read_rgb(d/'full.rgb')
    second=x.read_rgb(d/'repeat.rgb')
    errs=[]
    for a,b in zip(first,second,strict=True):
        err=np.linalg.norm(a.astype(float)-b)
        magnitude=np.linalg.norm(b.astype(float))
        limit=3*read(R/'noise.json')['levels']['full']
        assert err<=(1.e-5*magnitude if magnitude>limit else limit),(d,err,magnitude)
        errs.append(err/max(magnitude,1.e-12))
    assert np.isfinite(first).all()
    return max(errs)

def targets():
    confirm()
    assert read(D/'protocol.json')['gt_hash']==digest(E/'rigs.json')
    gt=read(E/'rigs.json')
    folder=packs('p0')
    with staged(P,overlay()):
        root=host.jobs(E,'targets','x-render',[host.cfg(k.split('-')[0],k+'-'+m,m,T,rig=gt[k]['rig'])
                                              for k in KEYS for m in 'AC'])
    for k in KEYS:
        s=k.split('-')[0]
        for m in 'AC':
            base=k+'-'+m
            d=root/base
            assert digest(d/'receivers.txt')==digest(acq(m)/(s+'-0')/'receivers.txt')
            stable(d)
            values=x.read_rgb(d/'full.rgb')
            assert len(values)==3 and np.isfinite(values).all()
            y=x.display(torch.from_numpy(values)).numpy()
            for n in (1,3): x.deliver(folder/'targets'/f'{base}-{n}.rgb',y[:n])
            x.start(folder,base,s,acq(m))
    save(folder/'inputs.json',bindings('p0'))

def bindings(which):
    folder=packs(which)
    values={}
    for k,m,a in order(which):
        base=k+'-'+m
        if base in values: continue
        s=k.split('-')[0]
        start=folder/'starts'/(base+'.json')
        pre=x.prefix(s,3,acq(m),read(start))
        if which=='p1':
            extra=[charge(O/'additional'/f'{s}-{v}') for v in T[1:]]
            pre['extra_s']=sum(r['total_s'] for r in extra)
            pre['seconds']+=pre['extra_s']
            pre['train_cameras']+=int(sum(r['images'] for r in extra))
        values[base]=dict(prefix=pre,start=digest(start),target=digest(folder/'targets'/(base+'-3.rgb')))
    return values

def native(which='p0'):
    confirm()
    folder=packs(which)
    inputs=bindings(which)
    assert inputs==read(folder/'inputs.json')
    tasks=[]
    for k,m,a in order(which):
        base=k+'-'+m
        start=read(folder/'starts'/(base+'.json'))
        tasks.append(lm_task(k.split('-')[0],tag(which,k,m,a),m,a,base+'-3',start,folder,inputs[base]['prefix']['seconds']))
    with staged(P,overlay()):
        run_jobs(folder,'solve','x-lm',tasks)

def al():
    confirm()
    folder=packs('p0')
    assert torch.cuda.is_available()
    with staged(P,overlay()):
        for s in SCENES:
            def trial():
                for k in KEYS:
                    if k.split('-')[0]==s:
                        x.trial(folder,k+'-A',s,'AL7-3',acq('A'))
            if not all((folder/'estimates'/(k+'-A-AL7-3')/'solution.json').exists()
                       for k in KEYS if k.split('-')[0]==s):
                old.physics(s,W/('physics-'+str(time.time_ns())),trial)

from scipy.optimize import least_squares
from e38_x_search import LO,HI

def joint_selector(y,dark,columns,xyz):
    """Greedy positive display-space correlation, bounded nonlinear refit after each addition."""
    y=np.asarray(y,dtype='f8').reshape(-1)
    base=dark.astype('f8').reshape(-1)
    cols=(columns.reshape(len(columns),-1)-base).astype('f4')
    assert cols.shape==(len(xyz),len(y)) and len(y)==90000
    def curve(x):
        x=-np.expm1(-np.maximum(0.,x))
        return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    atoms=curve(columns.reshape(len(columns),-1))-curve(base)
    atoms/=np.maximum(np.linalg.norm(atoms,axis=1,keepdims=True),1e-12)
    legal=np.ones(len(xyz),bool)
    ids=[]; powers=[]; trace=[]
    residual=curve(base)-y
    for k in range(7):
        score=-(atoms@residual)
        score[~legal]=-np.inf
        i=int(score.argmax())
        assert legal[i]
        legal&=np.linalg.norm(xyz-xyz[i],axis=1)>=.05
        ids.append(i)
        sub=cols[ids].astype('f8')
        def value(v):
            return curve(base+v@sub)-y
        fit=least_squares(value,[*powers,1.],bounds=(LO,HI),max_nfev=80,ftol=1e-8)
        powers=fit.x.tolist()
        residual=fit.fun
        trace.append(dict(index=i,dot=score[i],mse=np.mean(residual**2),powers=powers,stop=int(fit.status)))
    return np.column_stack([xyz[ids],powers]).astype('f4'),trace


def joint():
    confirm()
    assert read(D/'gates-p0.json')['trigger']
    tasks=[]
    for s in SCENES:
        for v in T[1:]:
            task=x.basis_task(s,v,'A')
            task.update(x_dir=[],x_pos=[],pool_override=list(map(vec,pool(s))))
            tasks.append(task)
    with staged(P,overlay()):
        host.jobs(O,'additional','x-basis',tasks)
    folder=packs('p1')
    for k in KEYS:
        base=k+'-A'
        s=k.split('-')[0]
        dest=folder/'starts'/(base+'.json')
        if dest.exists(): continue
        t=time.perf_counter()
        f=base+'-3.rgb'
        data=packs('p0')/'targets'/f
        put(folder/'targets'/f,data.read_bytes(),True)
        target=x.read_rgb(data)
        ys=[]; ds=[]; cs=[]; meta=[]
        for i,(v,g) in enumerate(zip(T,x.geometries(s,T))):
            d=(acq('A') if v==0 else O/'additional')/f'{s}-{v}'
            ys.append(target[i,g['ids']])
            ds.append(np.fromfile(d/'basis.f32','<f4',count=30000))
            cs.append(np.fromfile(d/'columns.f32','<f4').reshape(256,30000))
            meta.append(digest(d/'columns.f32'))
        lamps,trace=joint_selector(np.concatenate(ys),np.concatenate(ds),np.concatenate(cs,axis=1),pool(s))
        save(dest,dict(key=base,scene=s,rig=pose(lamps),history=trace,selector_s=time.perf_counter()-t,
                     input=digest(data),columns=meta))
    save(folder/'inputs.json',bindings('p1'))

if __name__=='__main__':
    setup()
    assert sys.argv[1] in ['prepare','lock','targets','native','al']
    globals()[sys.argv[1]]()
