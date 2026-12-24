"""Offline statistics of frozen returns. A scene, view, lamp or query never adds a GT."""
from e40_base import *
from e39_metrics import best,score,code,metric,I,PERM
from blackbox_e37_o_report import evaluate

def bottleneck(points,gt):
    x=np.array([[v['p'][k] for k in 'xyz'] for v in gt],np.float32).astype(float)
    d=np.linalg.norm(x[:,None]-points[None,:,:],axis=-1)
    def ok(cut):
        owner={}
        def assign(i,seen):
            for j in np.flatnonzero(d[i]<=cut):
                if j in seen: continue
                seen.add(j)
                if j not in owner or assign(owner[j],seen):
                    owner[j]=i
                    return True
            return False
        return all(assign(i,set()) for i in I)
    vals=np.unique(d)
    a,b=0,len(vals)-1
    while a<b:
        k=(a+b)//2
        if ok(vals[k]): b=k
        else: a=k+1
    return vals[a]

def edit(maps,base,gt,rig,noise,perm=None):
    match=evaluate(gt,rig)
    geo=np.asarray(match['estimate_slots'])
    tr=best(sum(maps[v] for v in T)) if perm is None else perm
    m=maps[3]+maps[4]
    opt=best(m)
    gg,pp,gp=m
    power=np.diag(gg)
    estimate=np.diag(pp)
    mul=np.divide(gp.clip(min=0),estimate[None,:],out=np.zeros_like(gp),where=estimate[None,:]>0)
    err=np.maximum(0,power[:,None]-mul*gp)
    losses=err[I,PERM].sum(1)
    sp=PERM[losses.argmin()]
    peak=int(power.argmax())
    num=metric(m)[I,geo]
    def ratio(x,y,n):
        return float(np.sqrt(x/y)) if y>(3*noise)**2*2*n else None
    den=float(power.sum())
    rest=I!=peak
    scale=ratio(losses.min(),den,7)
    e,t,b=[score(m,q) if scale is not None else None for q in (geo,tr,opt)]
    if scale is not None:
        assert scale<=b+1.e-7 and b<=min(e,t)+1.e-7
    details=[]
    for i,j in enumerate(geo):
        rel=ratio(num[i],power[i],1)
        details.append(dict(**base,lamp=i+1,slot=j+1,position_cm=match['position_cm'][i],
            intensity_relative=match['relative_I'][i],numerator=num[i],denominator=power[i],
            absolute=np.sqrt(num[i]),relative=rel,low_signal=rel is None,strongest=i==peak))
    r=dict(**base,geo=code(geo),train=code(tr),best=code(opt),scaled=code(sp),multipliers=encode(mul[I,sp]),
           E_geo=e,E_train=t,E_best=b,E_scale=scale,E_rest=ratio(num[rest].sum(),power[rest].sum(),6),
           strong=peak+1,E_strong=details[peak]['relative'],strong_share=power[peak]/den if den else None,
           physical=match['match_count'],d_max=match['position_cm'].max()/100.)
    return r,details,tr

def gain(ref,val,tol):
    if ref is None or val is None or ref<=tol: return None
    return 1-val/ref

def med(arr):
    vals=[v for v in arr if v is not None]
    return float(np.median(vals)) if vals else None

def comparisons(p0,p1,tol):
    plans=[('H-C','C','C3','H1'),('H-A','A','C3','H1'),
           ('T-C3','A','C3','AL7'),('T-H1','A','H1','AL7')]
    if p1: plans += [('P1-C3','A','C3','C3'),('P1-H1','A','H1','H1')]
    idx={r['id']:r for r in p0+p1}
    pairs=[];stats=[]
    for group,m,ref,test in plans:
        keys=['E_geo','E_rest','E_strong','E_train','E_best','E_scale','raw','d_max','S0_d_max','S0_E_geo','S0_E_rest',
              'S0_raw','seconds','A','C','D','A_edit','C_edit']
        if m=='A': keys+=['BC','insert','B','B_edit']
        for field in keys:
            subset=[]
            for k in KEYS:
                a=idx[tag('p0',k,m,ref)]
                b=idx[tag('p1' if group.startswith('P1') else 'p0',k,m,test)]
                x,y=a.get(field),b.get(field)
                valid=a['valid'] and b['valid'] and x is not None and y is not None
                delta=y-x if valid else None
                v=dict(group=group,metric=field,key=k,scene=k.split('-')[0],reference=a['id'],test=b['id'],
                    ref_value=x,test_value=y,delta=delta,gain=gain(x,y,tol) if valid else None,
                    status=('missing' if not valid else 'tie' if abs(delta)<=tol else 'win' if delta<0 else 'loss'),
                    severe=bool(valid and y>1.25*x and delta>.005))
                pairs.append(v)
                subset.append(v)
            for scope in ['all']+SCENES+['omit-'+s for s in SCENES]:
                q=[r for r in subset if scope=='all' or scope==r['scene'] or (scope.startswith('omit-') and scope[5:]!=r['scene'])]
                g=[r['gain'] for r in q]
                stats.append(dict(group=group,metric=field,scope=scope,count=len(q),
                    **{f:sum(r['status']==f for r in q) for f in ('win','loss','missing','tie')},
                    severe=sum(r['severe'] for r in q),denominators=sum(x is not None for x in g),
                    ref_median=med([r['ref_value'] for r in q]),test_median=med([r['test_value'] for r in q]),median_gain=med(g)))
    return pairs,stats

def decide(stats,init,p0,p1):
    def get(group,metric,scope='all'):
        return next(q for q in stats if q['group']==group and q['metric']==metric and q['scope']==scope)
    def passes(group,metric,minimum):
        r=get(group,metric)
        return r['denominators']==12 and r['median_gain']>=minimum
    c='H-C';a='H-A'
    valid=len(p0)==60 and all(q['valid'] for q in p0)
    high=dict(complete=get(c,'E_geo')['missing']==0,wins=get(c,'E_geo')['win']>=9,
        each_scene=all(get(c,'E_geo',s)['win']>=2 for s in SCENES),gain=passes(c,'E_geo',.15),
        rest=passes(c,'E_rest',0),safe=get(c,'raw')['severe']==0)
    expand=dict(high=all(high.values()),complete=get(a,'E_geo')['missing']==0,wins=get(a,'E_geo')['win']>=8,
        gain=passes(a,'E_geo',.1),safe=get(a,'raw')['severe']==0,insert=passes(a,'insert',0),BC=passes(a,'BC',0))
    over=sum(x['S0_d_max']>2*x['pool_d_max'] for x in init if x['phase']=='p0' and x['material']=='A')
    result=dict(valid=valid,high=high,high_pass=all(high.values()),expand=expand,expand_pass=all(expand.values()),
        over_twice=over,trigger=valid and not all(expand.values()) and over>=8,default='E31')
    if p1:
        assert result['trigger']
        k='P1-C3'
        decision=dict(complete=get(k,'E_geo')['missing']==0,position=passes(k,'S0_d_max',.2),
            wins=get(k,'E_geo')['win']>=8,gain=passes(k,'E_geo',.15),safe=get(k,'raw')['severe']==0)
        result.update(p1=decision,p1_pass=all(decision.values()))
    return result
