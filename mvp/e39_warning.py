"""Seal returns and rank them using training-only native interventions before opening evaluator."""
import itertools
import time
from datetime import datetime,timezone
from e39_solve import *
from e39_metrics import data,similarity,code,compact
from blackbox_e37_o_report import rig_columns
from blackbox_e38_o_evaluate import display

def now():
    return datetime.now(timezone.utc).isoformat()


def ledger():
    results=[]
    for k,n,m in itertools.product(KEYS,[1,3],['AL7','O7']):
        s=k.split('-')[0]
        start=read(O/'starts'/(k+'.json'))
        ident=f'{k}-{m}-{n}'
        pre=x.prefix(s,n,ACQ,start)
        cap=pre['seconds']
        count=pre['train_cameras']
        target=O/'targets'/f'{k}-{n}.rgb'
        checks={}
        if m=='O7':
            folder=O/'solve'/ident
            info=read(folder/'result.json')
            events=rows(folder/'scores.csv')
            for sec in (60,120,300):
                passed=[row for row in events if int(row['new_incumbent']) and cap+float(row['elapsed_s'])<=sec]
                if passed:
                    r=passed[-1]
                    checks[str(sec)]=dict(rig=rig_columns(r['rig_xyzI']),stage=r['stage'],seconds=cap+float(r['elapsed_s']),
                                        cameras=count+int(r['cameras']),mse=float(r['F']))
            actual=cap+x.charge(folder)['total_s']
            cameras=count+info['total_cameras']
        else:
            folder=O/'estimates'/ident
            info=read(folder/'solution.json')
            assert info['target_sha']==sha(target.read_bytes())
            for sec,r in info['checkpoints'].items():
                if r:
                    checks[sec]=dict(rig=x.pose(r['xyz_i']),stage=r['stage'],seconds=r['charged_s'],cameras=count,mse=r['mse'])
            actual=info['charged_s']
            cameras=count
        for sec in (60,120,300):
            if str(sec) not in checks and cap<=sec:
                checks[str(sec)]=dict(rig=start['rig'],stage='S0',seconds=cap,cameras=count)
        end=checks.get('300',{})
        results.append(dict(id=ident,key=k,n=n,method=m,scene=s,prefix=pre,total_s=actual,total_cameras=cameras,
            target_sha=sha(target.read_bytes()),start_sha=sha((O/'starts'/(k+'.json')).read_bytes()),stop=info['stop'],
            checkpoints=checks,rig=end.get('rig')))
    return results


def main():
    configure()
    confirm()
    sealed=O/'sealed.json'
    if not sealed.exists(): write_frozen(sealed,dict(utc=now(),results=ledger()))
    records=read(sealed)['results']
    tasks=[cfg(r['scene'],r['id'],'A',T[:r['n']],rig=r['rig'],x_edits=True,method='risk') for r in records if r['rig']]
    with staged(P,overlay()):
        folder=jobs(O,'warning','x-render',tasks)
    limits=read(D/'protocol.json')['noise']
    scores=[]
    for r in records:
        name=r['id']
        v=dict(id=name,key=r['key'],n=r['n'],method=r['method'],score=None,mse=None,share=None,abstain='no_return',pair='')
        if r['rig']:
            path=folder/name
            assert not (path/'failure.txt').exists(),name
            start=time.perf_counter()
            f,delta=data(path)
            assert len(f)==r['n']
            charge=x.charge(path)
            assert charge['images']==8*r['n'],(name,charge)
            signals=delta.reshape(7,-1)
            gram=signals@signals.T
            score,i,j,norm=similarity(gram)
            weak=norm.min()<=limits['d_noise']
            energy=np.square(delta[:,0]).sum(1)
            target=x.read_rgb(O/'targets'/f"{r['key']}-1.rgb")[0]
            mse=float(np.mean((display(f[0].astype(float)).reshape(-1,3)-target)**2))
            pos=np.asarray([[l['p'][k] for k in 'xyz'] for l in r['rig']])
            v.update(score=None if weak else score,pair='' if weak else code([i,j]),norms=compact(norm),
                     mse=mse,share=float(energy.max()/energy.sum()) if energy.sum() else None,
                     nearest=min(np.linalg.norm(a-b) for a,b in itertools.combinations(pos,2)),gram=compact(gram),
                     abstain='weak' if weak else '',cameras=int(charge['images']),native_s=charge['total_s'],
                     target_sha=r['target_sha'],full_sha=sha((path/'full.rgb').read_bytes()),compute_s=time.perf_counter()-start)
        scores.append(v)
    for al,o in zip(scores[::2],scores[1::2],strict=True):
        assert al['key']==o['key'] and al['n']==o['n']
        def cmp(field,tolerance=1e-12):
            a,b=al[field],o[field]
            if a is None or b is None: return 'abstain'
            return 'tie' if abs(a-b)<=tolerance else ('AL7' if a<b else 'O7')
        naive=cmp('mse')
        fallback=naive if naive in ('AL7','O7') else ('AL7' if o['mse'] is None and al['mse'] is not None else 'O7')
        raw=cmp('score',limits['score_noise'])
        for row in (al,o):
            row.update(risk_pick=raw,mse_pick=naive,share_pick=cmp('share'),
                       fallback=fallback,chosen=raw if raw in ('AL7','O7') else fallback)
    assert sum(q.get('cameras',0) for q in scores)<=768
    if not (D/'risk-freeze.json').exists():
        out('risk-blind.csv',scores)
        write_frozen(D/'risk-freeze.json',dict(utc=now(),scores=sha((D/'risk-blind.csv').read_bytes()),returns=sha(sealed.read_bytes())))
    print('Blind choices sealed',len(scores),flush=True)


if __name__=='__main__': main()
