"""Measure repeatability before collecting new targets and test the frozen E39 native steps."""
from itertools import combinations
from e40_base import *
from e40_cold import cases,groups
from e39_metrics import frame
from e39_lm import native_loss,load_geo,coords,PHYSICAL,image

def samples(d):
    raw={p.stem:frame(d,p.stem).astype(float) for p in d.glob('*.rgb')}
    for k,f in raw.items():
        yield k,('dim' if k.startswith('dim') else 'full'),f
    for j in range(1,8):
        for k in ['full','again','last']:
            yield k+'-dim'+str(j),'response',raw[k]-raw['dim'+str(j)]

def atlas(d):
    return dict(line.split(' ',1) for line in (d/'atlas.txt').read_text().splitlines())

def check_frames():
    noise=[]
    levels=dict(full=1.e-12,dim=1.e-12,response=1.e-12)
    relative=1.e-12
    for key in cases():
        refs=[dict((k,(t,x)) for k,t,x in samples(R/'cold'/f'ref-{i}-{key}'/key)) for i in range(3)]
        for k,(t,_) in refs[0].items():
            for a,b in combinations(range(3),2):
                x,y=refs[a][k][1],refs[b][k][1]
                dx=np.linalg.norm(x-y)
                sy=np.linalg.norm(y)
                levels[t]=max(levels[t],dx)
                noise.append(dict(id=key,runs=f'{a}-{b}',frame=k,type=t,view=0,width=448,height=256,exposure=1,
                                  absolute_l2=dx,relative=dx/sy if sy else None,reference=sy))
    out('noise.csv',noise)
    for r in noise:
        if r['reference']>3*levels[r['type']]:
            relative=max(relative,r['relative'])
    checks=[]
    for name,key,q,i in groups():
        d=R/'cold'/name/key
        ref=R/'cold'/('ref-0-'+key)/key
        sig=atlas(d)
        refsig=atlas(ref)
        assert len(sig)==10
        cam=read(d/'scene.json')['camera_ids']
        order={v.split('|')[0] for v in sig.values()}
        order_ok=order=={'1;2;3;4;5;6;7'}
        refdata=dict((k,x) for k,_,x in samples(ref))
        for k,t,x in samples(d):
            other='last' if t=='full' else 'last-'+k.split('-')[1] if t=='response' else k
            y=refdata[other]
            diff=x-y
            norm=np.linalg.norm(y)
            delta=np.linalg.norm(diff)
            low=norm<=3*levels[t]
            ok=delta<=3*levels[t] if low else delta/norm<=1.e-5
            fields=k.split('-')
            checks.append(dict(group=name,id=key,kind=name.split('-')[0],rep=i,warm=q[0],calibrate=q[1],frame=k,
                type=t,reference=other,sha=sha(x.tobytes()),max_abs=abs(diff).max(),abs_l2=delta,ref_l2=norm,
                relative=delta/norm if norm else None,low=low,order='/'.join(sorted(order)),order_ok=order_ok,
                atlas_equal=all(sig[u]==refsig[u] for u in fields),camera_ok=cam==read(ref/'scene.json')['camera_ids'],
                numeric_pass=ok,images=int(charge(d)['images']),seconds=charge(d)['total_s']))
    out('frame-recheck.csv',checks)
    good=all(r['numeric_pass'] and r['camera_ok'] and r['order_ok'] and r['atlas_equal']
             for r in checks if r['calibrate']==r['warm']=='1')
    save(R/'noise.json',dict(levels=levels,tie=relative,calibrated_stable=good))
    print('Production stable',good,levels,relative)
    assert good,'Inspect entire calibrated batches before freeze'

def steps():
    models=read(PREV/'lm-models.json')
    tasks=read(R/'steps.json')['tasks']
    result=[]
    for t in tasks:
        name=t['id']
        if name.endswith('-ref'): continue
        key,a,scale=name.rsplit('-',2)
        model=models[key+'-'+a]
        d=R/'steps'/name
        ref=R/'steps'/(key+'-ref')
        y=image(OLD/'P1/targets'/(key+'.rgb'))
        ids=load_geo(t['scene'])['ids']
        def loss(p):
            e=native_loss(image(p/'full.rgb'),y,ids)
            return e@e
        before=loss(ref)
        assert abs(before-model['residual_ss'])<=3.e-12
        legal=not (d/'failure.txt').exists()
        after=loss(d) if legal else None
        move=coords(t['rig'])-coords(model['center'])
        step=move/np.array(model['span'])
        pred=-2*np.dot(step,model['gradient'])-step@model['gram']@step
        gain=before-after if legal else None
        result.append(dict(id=name,case=key,material=key[-1],method=a,scale=float(scale)/100,
            legal=legal,actual_length=np.linalg.norm(move/PHYSICAL),F_before=before,F_after=after,prediction=pred,
            low_prediction=pred<=3.e-12,gain=gain,rho=gain/pred if legal and pred>3.e-12 else None,
            accepted=legal and gain>3.e-12,raw=digest(d/'full.rgb') if legal else '',**charge(d)))
    assert len(result)==48
    out('step-scale.csv',result)
    out('step-equal-e39.csv',[{k:v for k,v in r.items() if k not in ('rig',)} for r in rows(PREV/'lm-step.csv')])

if __name__=='__main__':
    steps()
    check_frames()
