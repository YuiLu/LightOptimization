"""Auditable seven-light Gram matrices. Rows index truth and columns index physical return slots."""
from functools import lru_cache
from itertools import permutations
import json,sys
import numpy as np
from e39_replay import A,W,D,V,sha,archive,out,rows,read
from blackbox_e37_o_report import evaluate

PERM=np.asarray(list(permutations(range(7))))
I=np.arange(7)
def compact(x):
    return json.dumps(np.asarray(x).tolist(),separators=(',',':'))


def frame(d,name):
    v=np.fromfile(d/(name+'.rgb'),'<f4').reshape(-1,256*448*3)
    assert np.isfinite(v).all()
    return v


@lru_cache(3)
def data(d):
    f=frame(d,'full')
    r=np.array([f.astype(float)-frame(d,'dim'+str(j)) for j in range(1,8)])
    return f,r


def similarity(m):
    n=np.sqrt(np.maximum(np.diag(m),0))
    a,b=np.triu_indices(7,1)
    cos=m[a,b]/np.maximum(n[a]*n[b],1e-100)
    j=int(cos.argmax())
    return float(cos[j]),int(a[j]),int(b[j]),n


def noise():
    values=[]
    for a,g in [('room-x2-AL7-1-AA','room-x2-ref-A'),('complex-x3-O7-1-BA','complex-x3-ref-A')]:
        raw,old=[data(W/'R/frames'/key) for key in (a,g)]
        ret,new=[data(W/'R/repeat'/key) for key in (a,g)]
        for key,(f,x),(h,y) in [(a,raw,ret),(g,old,new)]:
            for j,v in enumerate(V):
                u,w=x[:,j],y[:,j]
                values.append(dict(id=key,view=v,max_abs=float(abs(f[j]-h[j]).max()),
                              d_noise=float(np.linalg.norm(u-w,axis=1).max()),
                              score_noise=abs(similarity(u@u.T)[0]-similarity(w@w.T)[0]),
                              relative_noise=np.linalg.norm(u-w)/np.linalg.norm(u)))
    out('noise.csv',values)
    limits={k:max(1e-12,3*max(r[k] for r in values)) for k in ('d_noise','score_noise','relative_noise')}
    print('Thresholds',limits,flush=True)
    return limits


def mat(g,p):
    a=g@g.T
    b=p@p.T
    c=g@p.T
    return np.stack([a,b,c])


def unpack(r):
    return np.asarray([json.loads(r[k]) for k in ('gg','pp','gp')])


def metric(m):
    a,b,c=m
    return np.maximum(0,np.diag(a)[:,None]+np.diag(b)-2*c)


def best(m):
    v=metric(m)[I,PERM].sum(1)
    return PERM[v.argmin()]


def code(p):
    return ';'.join(map(str,np.array(p)+1))


def score(m,perm):
    den=np.trace(m[0])
    return float(np.sqrt(metric(m)[I,perm].sum()/den)) if den>0 else None


def error_gram(m,p):
    a,b,c=m
    return a+b[np.ix_(p,p)]-c[:,p]-c[:,p].T


def measures(maps,match,fit,base,frozen=None):
    held=maps[3]+maps[4]
    work=sum(maps[v] for v in fit) if frozen is None else None
    geo=np.asarray(match['estimate_slots'])
    tr=best(work) if frozen is None else frozen
    oracle=best(held)
    a,b,c=[score(held,p) for p in [geo,tr,oracle]]
    assert c is None or c<=min(a,b)+1e-10
    w=error_gram(held,geo)
    j,k=np.triu_indices(7,1)
    h=int(w[j,k].argmin())
    den=np.diag(held[0])
    num=np.maximum(0,np.diag(w))
    err=np.sqrt(num[den>1e-20]/den[den>1e-20])
    row=dict(**base,geo=code(geo),train=code(tr),best=code(oracle),E_geo=a,E_train=b,E_best=c,
             physical=match['match_count'],worst_lamp=float(err.max()) if len(err) else None,
             lowest_signal_lamp=int(den.argmin()+1),lowest_signal_absolute=np.sqrt(num[den.argmin()]),
             combined=score_combined(w,held[0]),negative_pair=code([j[h],k[h]]) if w[j[h],k[h]]<0 else '',
             min_cross=w[j[h],k[h]],per_lamp_abs=compact(np.sqrt(num)),per_lamp_signal=compact(np.sqrt(den)))
    return row,tr


def score_combined(w,g):
    return np.sqrt(max(0,w.sum())/g.sum()) if g.sum()>0 else None


def replay():
    arms,gt=archive()
    prev={r['id']:r for r in rows(A/'paired-90.csv')}
    old={(r['id'],int(r['view'])):r for r in rows(A/'x-cancellation.csv')}
    result=[];grams=[];bounds=[]
    for t in arms:
        key=t['id']
        ref=t['blind_id']+'-ref-'+t['condition'][-1]
        root=W/'R/frames'
        f,x=data(root/key)
        h,y=data(root/ref)
        s=read(root/key/'scene.json')
        assert s['range']==9 and s['camera_ids']==read(root/ref/'scene.json')['camera_ids']
        assert [r['id'] for r in s['camera_ids']]==list(V)
        for path in (root/key,root/ref):
            audit=(path/'atlas.txt').read_text().splitlines()
            assert len(audit)==9 and all(l.split(' ',1)[1]==audit[0].split(' ',1)[1] for l in audit)
        fit=list(map(int,t['fit_views'].split(';')))
        match=evaluate(gt[t['blind_id']],t['rig'])
        geo=np.array(match['estimate_slots'])
        maps={}
        for i,v in enumerate(V):
            if v not in (*fit,3,4): continue
            m=mat(y[:,i],x[:,i])
            maps[v]=m
            grams.append(dict(id=key,view=v,gg=compact(m[0]),pp=compact(m[1]),gp=compact(m[2])))
        item,_=measures(maps,match,fit,dict(id=key))
        item.update(old_sha=prev[key]['raw_sha256'],new_sha=sha(f[:3].tobytes()),old_E=float(prev[key]['edit']),
                    held_raw=max(np.linalg.norm(f[i].astype(float)-h[i])/np.linalg.norm(h[i].astype(float)) for i in (1,2)),
                    all_half=np.linalg.norm((f[1:3].astype(float)-frame(root/key,'allhalf')[1:3])-
                                           (h[1:3].astype(float)-frame(root/ref,'allhalf')[1:3]))/np.linalg.norm(y[:,1:3].sum(0)))
        result.append(item)
        g,p,w=[],[],[]
        for v in (3,4):
            a,b,c=maps[v]
            g.append(np.sqrt(np.diag(a)))
            p.append(np.sqrt(np.diag(b)[geo]))
            w.append(error_gram(maps[v],geo))
        g,p,w=map(np.array,(g,p,w))
        delta=max(np.max(abs(w[i][np.triu_indices(7)]-json.loads(old[key,v]['gram_upper']))) for i,v in enumerate((3,4)))
        total=w.sum(0)
        i,j=np.argsort(-total.diagonal())[:2]
        if np.linalg.norm(g[:,i])<np.linalg.norm(g[:,j]): i,j=j,i
        power=(g*g).sum()
        u=p[:,i]+g[:,j]
        v=np.sqrt(np.maximum(0,w[:,i,i]+w[:,j,j]+2*w[:,i,j]))
        upper=np.sqrt((total.trace()-total[i,i]-total[j,j]+(u**2+(u+v)**2).sum())/power)
        lower=np.sqrt(((p[:,PERM]-g[:,None,:])**2).sum((0,2)).min()/power)
        swap=geo.copy()
        swap[[i,j]]=geo[[j,i]]
        actual=score(maps[3]+maps[4],swap)
        assert lower<=item['E_best']+1e-8 and actual<=upper+1e-8
        bounds.append(dict(id=key,pair=code([i,j]),lower=lower,upper=upper,actual=actual,old_gram_delta=delta))
        print(key,round(item['E_geo'],5),round(item['E_train'],5),round(item['E_best'],5),item['old_sha']==item['new_sha'],flush=True)
    out('replay/matching.csv',result)
    out('replay/response-gram.csv',grams)
    out('replay/bounds.csv',bounds)


if __name__=='__main__':
    noise()
    if 'noise' not in sys.argv: replay()
