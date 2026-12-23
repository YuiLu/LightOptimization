"""Open truth only after the training-side seal. Re-deploy in each common evaluation environment."""
from e39_solve import *
from e39_metrics import measures,mat,code,compact,data,frame,score,similarity
from blackbox_e37_o_report import evaluate


def open_sealed():
    confirm()
    gate=read(D/'risk-freeze.json')
    assert sha((D/'risk-blind.csv').read_bytes())==gate['scores']
    assert sha((O/'sealed.json').read_bytes())==gate['returns']
    assert sha((E/'rigs.json').read_bytes())==read(D/'protocol.json')['gt_hash']
    return read(O/'sealed.json')['results'],read(E/'rigs.json')


def render():
    records,truth=open_sealed()
    targets=[(k,truth[k]['rig']) for k in KEYS]+[(r['id'],r['rig']) for r in records if r['rig']]
    with staged(P,overlay()):
        for variant in 'ABCDI':
            tasks=[]
            for name,rig in targets:
                s=name.split('-')[0]
                obj=dict(x_objects=read(B/'fixtures-v2.json')[s]) if variant=='I' else {}
                # Recapture A training views on evaluator side, keep them out of the risk ledger.
                views=H+T if variant=='A' else H
                tasks.append(cfg(s,name,'A' if obj else variant,views,rig=rig,x_edits=variant in 'ABC',**obj))
            jobs(E,'score-'+variant,'x-render',tasks)
    print('Native scoring complete',flush=True)


def raw(a,b):
    den=np.linalg.norm(b.astype(float))
    return np.linalg.norm(a.astype(float)-b)/den if den else None


def summarize():
    records,truth=open_sealed()
    results=[];mapping=[];grams=[];cost=[];transfer=[];details=[]
    risk={r['id']:r for r in rows(D/'risk-blind.csv')}
    for r in records:
        name,k,n,s=r['id'],r['key'],r['n'],r['scene']
        base=dict(id=name,key=k,scene=s,n=n,method=r['method'])
        cost.append(dict(**base,seconds=r['total_s'],native_cameras=r['total_cameras'],faces=r['prefix']['faces'],
                         start_s=r['prefix']['seconds'],stop=r['stop'],warning_cameras=risk[name].get('cameras'),
                         warning_s=risk[name].get('native_s'),compute_s=risk[name].get('compute_s')))
        item=dict(**base,legal=False)
        results.append(item)
        if not r['rig']: continue
        match=evaluate(truth[k]['rig'],r['rig'])
        item.update(legal=True,start=r['start_sha'],target=r['target_sha'],physical=match['match_count'])
        train=None
        for variant in 'ABCDI':
            path=E/('score-'+variant)
            ret,ref=path/name,path/k
            for d in (ret,ref):
                assert (d/'complete').exists() and not (d/'failure.txt').exists(),d
            f,h=frame(ret,'full'),frame(ref,'full')
            obs=dict(**base,material=variant,V3=raw(f[0],h[0]),V4=raw(f[1],h[1]),
                     full_sha=sha((ret/'full.rgb').read_bytes()),truth_sha=sha((ref/'full.rgb').read_bytes()))
            obs['worst']=max(obs['V3'],obs['V4'])
            item[variant]=obs['worst']
            if variant=='I':
                m=np.unpackbits(np.frombuffer((B/f'{s}.bits').read_bytes(),'u1')).reshape(2,-1).astype(bool)
                item['insert']=obs['insert']=raw(f.reshape(2,-1,3)[m],h.reshape(2,-1,3)[m])
            if variant in 'ABC':
                _,x0=data(ret)
                _,g=data(ref)
                maps={}
                for j,v in enumerate(H+T[:n] if variant=='A' else H):
                    u=maps[v]=mat(g[:,j],x0[:,j])
                    grams.append(dict(id=name,material=variant,view=v,gg=compact(u[0]),pp=compact(u[1]),gp=compact(u[2])))
                row,train=measures(maps,match,T[:n],dict(**base,material=variant),train)
                row['all_half']=raw(f[:2].astype(float)-frame(ret,'allhalf')[:2],h[:2].astype(float)-frame(ref,'allhalf')[:2])
                mapping.append(row)
                if variant=='A':
                    for key in ('E_geo','E_train','E_best','negative_pair','min_cross','worst_lamp'):
                        item[key]=row[key]
                    pair=risk[name]['pair']
                    if pair:
                        inverse=np.argsort(match['estimate_slots'])
                        item['predicted_pair']=code(sorted(inverse[int(v)-1] for v in pair.split(';')))
                        if row['negative_pair']: item['located']=row['negative_pair']==item['predicted_pair']
                for key in ('E_geo','E_train','E_best'):
                    obs[key]=row[key]
                    obs[key+'_delta']=row[key]-item[key]
            transfer.append(obs)
        item['BC']=max(item['B'],item['C'])
        print(name,item['E_geo'],flush=True)
    out('paired-48.csv',results)
    out('matching.csv',mapping)
    out('response-gram.csv',grams)
    out('transfer.csv',transfer)
    out('cost.csv',cost)


if __name__=='__main__':
    if sys.argv[1]=='render':
        render()
    summarize()
