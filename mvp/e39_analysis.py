"""Pairwise choices and promotion gates. Never import Unity or a solver here."""
from collections import Counter
from itertools import product
import json
import numpy as np
from e39_replay import D,W,A,rows,read,out,sha
from e39_metrics import code,unpack,metric,error_gram,score,best,PERM,I,compact

def number(r,k):
    return float(r[k]) if r.get(k) not in (None,'') else None


def gain(x,y,tol=1.e-12):
    return (x-y)/x if x is not None and y is not None and x>tol else None


def median(values):
    data=[v for v in values if v is not None and v!='']
    return float(np.median(np.asarray(data,float))) if data else None


def winner(a,b,tol):
    if a is None or b is None: return 'missing'
    if abs(a-b)<=tol: return 'tie'
    return 'AL7' if a<b else 'O7'


def slots(r,name):
    return np.array([int(q)-1 for q in r[name].split(';')])


def pair_statistics():
    spec=read(D/'protocol.json')
    choices={v['id']:v for v in rows(D/'risk-blind.csv')}
    assert read(D/'risk-freeze.json')['scores']==sha((D/'risk-blind.csv').read_bytes())
    outcomes={v['id']:v for v in rows(D/'paired-48.csv')}
    assert len(outcomes)==len(choices)==48 and choices.keys()==outcomes.keys()
    tol=spec['noise']['relative_noise']
    table=[]
    diagnostic=[]
    measures=['E_geo','E_train','E_best','A','B','C','D','BC','insert']
    for k in spec['order']:
        scene=k.split('-')[0]
        def arm(method,n):
            return outcomes[f'{k}-{method}-{n}']
        for n in (1,3):
            al,o=arm('AL7',n),arm('O7',n)
            signals=choices[al['id']]
            true=winner(number(al,'E_geo'),number(o,'E_geo'),tol)
            if true in ('O7','AL7'):
                worse=al if true=='O7' else o
                change=gain(number(worse,'E_geo'),number(worse,'E_train'),tol)
            else:
                worse={}
                change=None
            baseline=arm(signals['fallback'],n)
            for rule,pick in [('S',signals['risk_pick']),('MSE',signals['mse_pick']),('share',signals['share_pick']),
                              ('O7','O7'),('AL7','AL7')]:
                choice=pick if pick in ('AL7','O7') else signals['fallback']
                dst=arm(choice,n)
                if true=='missing': status='missing'
                elif pick=='abstain': status='abstain'
                elif pick=='tie': status='prediction_tie'
                elif true=='tie': status='outcome_tie'
                else: status='win' if choice==true else 'loss'
                row=dict(key=k,scene=scene,n=n,rule=rule,pick=pick,choice=choice,true_lower=true,status=status,
                         worse=worse.get('id'),worse_E_geo=worse.get('E_geo'),worse_E_train=worse.get('E_train'),
                         worse_E_best=worse.get('E_best'),mapping_gain=change,
                         mapping_major=bool(change is not None and change>=.5),baseline=signals['fallback'])
                for field in measures:
                    a,b=number(baseline,field),number(dst,field)
                    row[field]=b
                    row[field+'_gain']=gain(a,b,tol)
                x,y=number(baseline,'A'),number(dst,'A')
                row['severe']=x is not None and y is not None and y>x*1.25 and y-x>.005
                table.append(row)
        for first,second in [(arm('O7',3),arm('AL7',3)),(arm('O7',1),arm('AL7',1)),
                              (arm('O7',1),arm('O7',3)),(arm('AL7',1),arm('AL7',3))]:
            for field in measures:
                a,b=number(first,field),number(second,field)
                diagnostic.append(dict(scene=scene,key=k,reference=first['id'],test=second['id'],
                    contrast=first['id'][len(k)+1:]+' to '+second['id'][len(k)+1:],metric=field,
                    ref_value=a,test_value=b,relative_gain=gain(a,b,tol)))
    return table,diagnostic


def summarize(table):
    out=[]
    scenes=sorted({r['scene'] for r in table})
    for n,r,s in product([1,3],['S','MSE','share','O7','AL7'],['all']+scenes):
        sub=[q for q in table if q['n']==n and q['rule']==r and (s=='all' or s==q['scene'])]
        assert len(sub)==(12 if s=='all' else 4)
        counts=Counter(q['status'] for q in sub)
        row=dict(n=n,rule=r,scene=s,GT=len(sub),**{k:counts[k] for k in ('win','loss','prediction_tie','outcome_tie','abstain','missing')},
                 severe=sum(int(v['severe']) for v in sub),mapping_major=sum(int(v['mapping_major']) for v in sub))
        for field in ('E_geo','E_train','E_best','A','BC','insert'):
            row[field+'_median']=median(v[field] for v in sub)
            row[field+'_median_gain']=median(v[field+'_gain'] for v in sub)
        out.append(row)
    return out


def decisions(table,stats):
    def row(rule,scene='all'):
        return next(r for r in stats if r['n']==1 and r['rule']==rule and r['scene']==scene)
    scenes=sorted({t['scene'] for t in table})
    s=row('S')
    vs=max(row(r)['win'] for r in ('MSE','share','O7','AL7'))
    base=[t for t in table if t['rule']=='S' and t['n']==1]
    checks=dict(all_pairs=s['missing']==0 and all(v['E_geo_gain'] is not None and v['A_gain'] is not None for v in base),
         nine=s['win']>=9,each_scene=all(row('S',v)['win']>=2 for v in scenes),
         over_best=s['win']>=vs+2,median_gain=(s['E_geo_median_gain'] or 0)>=.15,no_severe=s['severe']==0)
    return dict(checks=checks,warning_pass=all(checks.values()),best_naive=vs,
         mapping_main=s['mapping_major']>=8 and all(row('S',v)['mapping_major']>=2 for v in scenes),
         train_gain_positive=(s['E_train_median_gain'] or 0)>0,default='E31')


def transfer_summary(contrast):
    stats=[]
    for key,field in sorted(set((v['contrast'],v['metric']) for v in contrast)):
        for s in ['all']+sorted(set(r['scene'] for r in contrast)):
            sub=[v for v in contrast if v['contrast']==key and v['metric']==field and (s=='all' or s==v['scene'])]
            gains=[v['relative_gain'] for v in sub if v['relative_gain'] is not None]
            stats.append(dict(scene=s,contrast=key,metric=field,count=len(gains),test_lower=sum(g>0 for g in gains),
                              ref_median=median(v['ref_value'] for v in sub),test_median=median(v['test_value'] for v in sub),
                              median_relative_gain=median(gains)))
    return stats


def lamp_metrics(prefix,limits):
    mapping=rows(D/prefix/'matching.csv')
    capture=rows(D/prefix/'response-gram.csv')
    by={}
    for r in capture:
        by.setdefault((r['id'],r.get('material',r['id'][-1])),{})[int(r['view'])]=unpack(r)
    results=[];groups=[]
    for r in mapping:
        name=r['id']
        material=r.get('material',r['id'][-1])
        M=by[name,material]
        m=M[3]+M[4]
        geo=slots(r,'geo')
        p=slots(r,'train')
        opt=slots(r,'best')
        assert all(sorted(perm)==list(range(7)) for perm in (geo,p,opt))
        assert np.allclose(score(m,best(m)),number(r,'E_best'),atol=1e-10)
        if material=='A':
            work=sum(M[i] for i in M if i not in (3,4))
            assert np.isclose(score(work,best(work)),score(work,p))
        for tag,link in [('geo',geo),('train',p),('best',opt)]:
            w=error_gram(m,link)
            assert np.isclose(score(m,link),number(r,'E_'+tag))
            den=np.diag(m[0])
            for j,g in enumerate(den):
                num=max(0.,w[j,j])
                low=np.sqrt(g)<=limits['d_noise']
                results.append(dict(id=name,material=material,mapping=tag,gt=j+1,slot=link[j]+1,
                   numerator=num,denominator=g,absolute=np.sqrt(num),relative=np.sqrt(num/g) if g>0 else None,
                   low_signal=bool(low),share=num/np.trace(w) if np.trace(w)>0 else None))
            if tag=='geo':
                for i,j in zip(*np.triu_indices(7,1)):
                    pair=link.copy()
                    pair[i],pair[j]=link[j],link[i]
                    pair_energy=w[i,i]+w[j,j]
                    groups.append(dict(id=name,material=material,gt_pair=code([i,j]),cross=w[i,j],
                        pair_energy=pair_energy,uncancelled_fraction=(pair_energy+2*w[i,j])/pair_energy if pair_energy>0 else None,
                        after_swap=score(m,pair)))
    return results,groups


def main():
    cfg=read(D/'protocol.json')
    table,pairs=pair_statistics()
    stats=summarize(table)
    out('risk-eval.csv',table)
    out('risk-summary.csv',stats)
    out('contrasts.csv',pairs)
    out('contrast-summary.csv',transfer_summary(pairs))
    for directory in ('','replay/'):
        lamps,groups=lamp_metrics(directory,cfg['noise'])
        out(directory+'edit-errors.csv',lamps)
        out(directory+'groups.csv',groups)
    gates=decisions(table,stats)
    (D/'gates.json').write_bytes((json.dumps(gates,indent=2)+'\n').encode())
    print(gates)
    for r in stats:
        if r['scene']=='all': print(r['n'],r['rule'],r['win'],r['E_geo_median_gain'],r['severe'])


if __name__=='__main__': main()
