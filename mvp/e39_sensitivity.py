"""Secondary robustness checks using existing evaluation-side repeats only."""
import collections
from e39_replay import rows,out,D
from e39_analysis import pair_statistics,median,gain


def report():
    score=rows(D/'training-recheck.csv')
    pairs=rows(D/'risk-eval.csv')
    original=rows(D/'risk-blind.csv')
    arms={r['id']:r for r in rows(D/'paired-48.csv')}
    flagged={(r['key'],r['n']) for r in score if r['audit_flag']=='True'}
    result=[]
    for n in ('1','3'):
        for subset in ('sealed','repeat_diagnostic','exclude_flagged'):
            for rule,key in [('S','pick'),('MSE','mse_pick'),('share','share_pick'),('O7',None),('AL7',None)]:
                choices=[]
                for r in pairs:
                    if r['n']!=n or r['rule']!=rule: continue
                    if subset=='exclude_flagged' and (r['key'],n) in flagged: continue
                    t=next(u for u in score if u['key']==r['key'] and u['n']==n)
                    select=t[key] if subset=='repeat_diagnostic' and key else r['pick']
                    choices.append((r['key'],select,select==r['true_lower']))
                picked=[arms[f'{k}-{s}-{n}'] for k,s,ok in choices]
                result.append(dict(n=n,scope=subset,rule=rule,GT=len(choices),correct=sum(v[-1] for v in choices),
                        median_edit=median(a['E_geo'] for a in picked),median_raw=median(a['A'] for a in picked)))
    out('sensitivity.csv',result)
    print('Single-view correct choices')
    for scope in ('sealed','repeat_diagnostic','exclude_flagged'):
        print(scope,[r['correct'] for r in result if r['scope']==scope and r['n']=='1'])
    rates=[]
    for n in ('1','3'):
        for scene in ['all','inside','museum','alchemist']:
            for rule in ['sealed','repeat_diagnostic']:
                actual=hits=0
                for v in score:
                    if n!=v['n'] or scene!='all' and not v['key'].startswith(scene+'-'): continue
                    a=arms[v['id']]
                    r=next(row for row in rows(D/'matching.csv') if row['material']=='A' and row['id']==v['id'])
                    pair=v['pair' if rule=='repeat_diagnostic' else 'original_pair']
                    if pair and a['negative_pair']:
                        code=r['geo'].split(';')
                        true=';'.join(map(str,sorted(code.index(k)+1 for k in pair.split(';'))))
                        actual+=1
                        hits+=int(true==a['negative_pair'])
                rates.append(dict(n=n,scene=scene,scope=rule,hits=hits,eligible_arms=actual))
    out('localization.csv',rates)


if __name__=='__main__': report()
