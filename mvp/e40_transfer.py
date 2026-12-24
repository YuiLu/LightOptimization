"""Complete the P1 four-cell comparison at S0 without changing primary scores.

Re-use the sealed A starts, their training-response permutation and P0 references.
No optimizer is run here. Alchemist C is deployed in separate cold editors.
"""
from e40_base import *
from e40_solve import confirm,host,staged,overlay,P,acq
from e40_eval import participants,evaluate_shot,raw,location
from e39_metrics import data,frame,mat,compact
from e40_metrics import edit

def jobs(items,config):
    groups={}
    for m in 'BCI':
        for r in items:
            s,ident=r['scene'],r['id']
            batch='s0-'+m
            if m=='C' and s=='alchemist': batch+='-'+ident
            kw=dict(x_objects=config['inherited']['objects'][s]) if m=='I' else {}
            t=host.cfg(s,ident,'A' if m=='I' else m,T+H if m=='C' else H,rig=r['rig'],x_edits=m!='I',**kw)
            groups.setdefault((m,batch),[]).append(t)
    with staged(P,overlay()):
        for (m,batch),tasks in groups.items():
            path=host.jobs(E,batch,'x-render',tasks)
            for t in tasks:
                yield m,t['id'],path/t['id']

def supplement():
    confirm()
    config=read(D/'protocol.json')
    plans={}
    matches={}
    for w in ['p0','p1']:
        items,gt=participants(w)
        for r in items:
            if r['stage']=='S0' and r['fit']=='A':
                plans[r['id']]=r
        for r in rows(D/('p1' if w=='p1' else '')/'matching.csv'):
            if r['stage']=='S0' and r['material']=='A':
                matches[r['id']]=np.asarray([int(x)-1 for x in r['train'].split(';')])
    assert len(plans)==24 and set(matches)==set(plans)
    paths={(m,i):d for m,i,d in jobs(plans.values(),config)}
    assert len(paths)==72
    transfers=[]; grams=[]; mapping=[]; details=[]; checks=[]
    by_id={}
    for ident,r in plans.items():
        s,k=r['scene'],r['key']
        scores=by_id[ident]={}
        for m in 'BCI':
            d=paths[m,ident]
            ref=location('p0',m,k)
            receipt=evaluate_shot(d,m)
            reference=evaluate_shot(ref,m)
            assert receipt['camera_sha']==reference['camera_sha'] and receipt['receivers']==reference['receivers']
            if m!='I': assert receipt['receivers']==digest(acq('C')/(s+'-0')/'receivers.txt')
            checks.append(receipt)
            f,y=frame(d,'full'),frame(ref,'full')
            a,b,u=raw(f[-2],y[-2])
            c,h,v=raw(f[-1],y[-1])
            base={k0:v0 for k0,v0 in r.items() if k0!='rig'}
            base['material']=m
            q=dict(**base,V3=u,V4=v,V3_ss=a,V3_gt=b,V4_ss=c,V4_gt=h,worst=max(u,v),
                   full=digest(d/'full.rgb'),truth=digest(ref/'full.rgb'),job=receipt['job'])
            transfers.append(q)
            if m=='I':
                mask=np.unpackbits(np.fromfile(host.B/(s+'.bits'),'u1')).reshape(2,-1).astype(bool)
                a,b,z=raw(f.reshape(2,-1,3)[mask],y.reshape(2,-1,3)[mask])
                q.update(insert=z,insert_ss=a,insert_gt=b)
                scores['S0_insert']=z
            else:
                scores['S0_'+m]=q['worst']
                actual,truth=data(d)[1],data(ref)[1]
                maps={}
                for j,view in enumerate(T+H if m=='C' else H):
                    matrix=maps[view]=mat(truth[:,j],actual[:,j])
                    grams.append(dict(id=ident,material=m,view=view,gg=compact(matrix[0]),pp=compact(matrix[1]),gp=compact(matrix[2])))
                row,lamps,_=edit(maps,base,gt[k]['rig'],r['rig'],config['noise']['levels']['response'],matches[ident])
                details.extend(lamps)
                mapping.append(row)
                q.update({x:row[x] for x in row if x.startswith('E_')})
        scores['S0_BC']=max(scores['S0_B'],scores['S0_C'])
    for name,table in [('response-gram',grams),('matching',mapping),('edit-errors',details),('transfer',transfers),('stability',checks)]:
        out('s0/'+name+'.csv',table)
    return by_id

def four_cells(starts):
    results=[]
    for phase,file in [('p0','paired-60.csv'),('p1','init-24.csv')]:
        costs={r['id']:r for r in rows(D/'cost.csv')}
        for r in rows(D/file):
            if r['material']!='A' or r['method']=='AL7': continue
            k=r['key']
            extra=starts[tag(phase,k,'A','S0')]
            scores=dict(r,**extra)
            results.append(dict(phase=phase,key=k,id=r['id'],method=r['method'],
                **{p+v:scores[p+v] for p in ('S0_','') for v in ('d_max','E_geo','E_rest','raw','BC','insert')},
                S0_seconds=costs[r['id']]['prefix_s'],seconds=r['seconds']))
    assert len(results)==48
    out('four-cells.csv',results)
    by={(x['phase'],x['key'],x['method']):x for x in results}
    comparisons=[]
    tol=read(D/'protocol.json')['noise']['tie']
    for method in ['C3','H1']:
        for k in KEYS:
            for field in ['d_max','E_geo','E_rest','raw','BC','insert','seconds']:
                for prefix in ('S0_',''):
                    x,y=[float(by[p,k,method][prefix+field]) for p in ('p0','p1')]
                    comparisons.append(dict(key=k,method=method,metric=prefix+field,V0=x,joint=y,delta=y-x,
                        gain=1-y/x if x>tol else None,win=y<x-tol,tie=abs(x-y)<=tol))
    out('four-cell-deltas.csv',comparisons)
