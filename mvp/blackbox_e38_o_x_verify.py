"""No Unity, torch or private data required for recomputing the E38-X comparisons."""
import csv
import hashlib
import io
import json
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from blackbox_e37_o_report import evaluate
from blackbox_e38_o_verify import D,ROOT,table,load,same,digest,decisions

DIR=D/'autolight'
def rows(name):
    return table('autolight/'+name)


def paired(data):
    lookup={(v['blind_id'],v['method'],v['condition']):v for v in data}
    ids=sorted(set(v['blind_id'] for v in data))
    assert len(ids)==6
    out=[]; group=[]
    def pair(method,baseline,metric='edit',c='A/A',target='A/A',both=False):
        key=method+' '+c+' vs '+baseline+' '+target+' '+metric
        block=[]
        metrics=['display_mse','held_raw','transfer','insert'] if both else [metric]
        for name in ids:
            a=lookup[name,method,c]
            b=lookup[name,baseline,target]
            valid=all(z['status']=='measured' and z['legal']=='True' and
                 all(z.get(k) and np.isfinite(float(z[k])) for k in ['held_raw']+metrics) for z in (a,b))
            row=dict(comparison=key,id=name,scene=a['scene'],test_id=a['id'],base_id=b['id'],valid=valid)
            if valid:
                old=float(b['held_raw']); new=float(a['held_raw'])
                valid=all(float(b[q])>3e-10 for q in metrics)
                row.update(valid=valid,base=float(b[metric]),test=float(a[metric]),noise=1e-10,
                    raw_old=old,raw_new=new,severe=new>1.25*old and new-old>.005,
                    reduced=float(b[metric])-float(a[metric]),
                    fraction=(1-float(a[metric])/float(b[metric])) if valid else None,
                    win=(all(float(a[q])<=float(b[q]) for q in metrics) if both
                         else float(a[metric])<float(b[metric])) if valid else False)
                for q in metrics:
                    row[q+'_change']=float(a[q])-float(b[q])
            out.append(row)
            block.append(row)
        ok=[q for q in block if q['valid']]
        wins=[q for q in ok if q['win']]
        scenes=len({q['scene'] for q in wins})
        severe=sum(q['severe'] for q in ok)
        decision=decisions(block)
        if both:
            decision='unknown' if len(ok)<6 else ('pass' if len(wins)>=4 and scenes==2 and severe==0 else 'fail')
        edit=[float(lookup[t['id'],method,c]['edit'])-float(lookup[t['id'],baseline,target]['edit'])
              for t in ok if lookup[t['id'],method,c].get('edit') and lookup[t['id'],baseline,target].get('edit')]
        med=np.median([q['fraction'] for q in ok]) if ok else None
        group.append(dict(comparison=key,valid=len(ok),wins=len(wins),win_scenes=scenes,severe=severe,
            median_relative=med,edit_delta_median=np.median(edit) if edit else None,decision=decision))
    pair('AL-H1','O7-1','display_mse',both=True)
    for a,b in [('AL-H1','AL-U1'),('AL-H3','AL-H1'),('O7-3','O7-1'),('AL7-3','AL7-1'),('O7-3','AL7-3')]:
        pair(a,b,'held_raw')
    for v in '13':
        pair('O7-'+v,'AL7-'+v)
        pair('AL7-'+v,'O7-'+v)
    for c in ('B/B','C/C','B/A','C/A'):
        pair('O7-1','AL7-1','held_raw',c,c)
        pair('O7-1','AL7-1','edit',c,c)
        for m in ('O7-1','AL7-1'):
            pair(m,m,'held_raw',c,'A/A')
            if c[0]!=c[-1]:
                pair(m,m,'held_raw',c,c[0]+'/'+c[0])
    return out,group


def export():
    for name,values in zip(('x-pairs','x-decisions'),paired(rows('paired-90'))):
        with (DIR/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for t in values for k in t)),lineterminator='\n')
            w.writeheader()
            w.writerows(values)


def verify():
    cfg=load('protocol.json')
    lock=load('autolight/x-lock.json')
    assert lock['protocol']==digest((D/'protocol.json').read_bytes())
    for name,value in lock['sources'].items():
        assert digest((ROOT/'mvp'/name).read_bytes().replace(b'\r\n',b'\n'))==value,name
    assert lock['order']==cfg['blind_ids']
    assert lock['views']==[0,5,6] and lock['held']==[3,4]
    assert len(rows('x-dev-capture'))==18 and all(float(v['cold_max_abs'])==0 for v in rows('x-dev-capture'))
    assert len(rows('x-dev-o7'))==4 and all(int(v['j_rank'])==28 and v['cold_repeat']=='True' for v in rows('x-dev-o7'))
    d=rows('paired-90')
    assert len(d)==90 and all(v['opened']=='True' for v in d)
    assert Counter(v['blind_id'] for v in d)=={name:15 for name in cfg['blind_ids']}
    c=rows('material-transfer')
    assert Counter(v['experiment'] for v in c)=={'transfer':84,'rebuild':24,'mismatch':24}
    assert len(rows('x-display-targets'))==36
    assert len(rows('x-checkpoints'))==270
    starts=defaultdict(set); checkpoints=defaultdict(list)
    photos=defaultdict(list); edits=defaultdict(list)
    for item in rows('x-views'):
        if item['stage']=='final':
            photos[item['id']].append(item)
    for item in rows('x-edits'):
        if item['stage']=='final':
            edits[item['id']].append(item)
    targets={}
    for scene in ('room','complex'):
        with ZipFile(DIR/('x-targets-'+scene+'.zip')) as z:
            assert len(z.namelist())==9
            for name in z.namelist():
                assert name.endswith(('-A-056.rgb','-B-0.rgb','-C-0.rgb'))
                buf=z.read(name)
                count=3 if name.endswith('056.rgb') else 1
                assert len(buf)==448*256*3*4*count
                x=np.frombuffer(buf,'<f4')
                assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1.00001
                for n in {1,count}:
                    targets[name.split('.')[0].rsplit('-',1)[0],n]=digest(buf[:n*448*256*3*4])
    with ZipFile(DIR/'x-inputs.zip') as inp,ZipFile(DIR/'x-returns.zip') as solver,ZipFile(DIR/'x-evaluator.zip') as audit:
        assert not any(s.startswith(('reference/','deploy/','targets/')) for s in inp.namelist()+solver.namelist())
        assert not any('-3/' in s or '-4/' in s for s in inp.namelist())
        sealed={v['id']:v for v in json.loads(audit.read('sealed-90.json'))}
        for t in json.loads(audit.read('checkpoints.json')):
            assert t.get('charged_s',0)<=t['limit']
            checkpoints[t['id']].append(t)
        for v in d:
            ident=v['id']
            name=v['blind_id']
            k=v['method']; c=v['condition'].replace('/','')
            n=int(k[-1]); case=name+'-'+c
            ref=json.loads(audit.read('reference/'+name+'.json'))['lamps']
            assert len(ref)==7
            assert v['target_sha256']==targets[name+'-'+c[0],n]
            assert v['fit_views']==('0' if n==1 else '0;5;6') and v['held_views']=='3;4'
            points=checkpoints[ident]
            assert [t['limit'] for t in points]==[60,120,300]
            if v['fixed']=='True':
                orig=inp.read(c+'/starts/'+case+'.json')
                assert digest(orig)==v['start_sha256']
                assert json.loads(orig)['input']==targets[name+'-'+c[0],1]
                starts[case].add(v['start_sha256'])
            base='solver/'+case+'-'+k+'/'
            if k.startswith('O7'):
                values=json.loads(solver.read(base+'result.json'))
                assert values['target_hash']==v['target_sha256']
                history=list(csv.DictReader(io.StringIO(solver.read(base+'scores.csv').decode('utf-8-sig'))))
                for t in points:
                    ok=[u for u in history if int(u['new_incumbent']) and float(u['elapsed_s'])+float(v['warm_s'])<=t['limit']]
                    assert bool(ok)==('rig' in t)
                    if ok:
                        same(ok[-1]['F'],t['mse'])
                        same(float(ok[-1]['elapsed_s'])+float(v['warm_s']),t['charged_s'])
            else:
                ret=json.loads(solver.read(base+'solution.json'))
                assert ret['target_sha']==v['target_sha256']
                trace=solver.read(base+'trace.jsonl')
                assert digest(trace)==ret['log_sha']
                for t in points:
                    snapshot=ret['checkpoints'][str(t['limit'])]
                    assert bool(snapshot)==('rig' in t)
                    if snapshot:
                        same(snapshot['charged_s'],t['charged_s'])
            if 'rig' not in sealed[ident]:
                assert v['status']=='failed' and not v['held_raw']
                continue
            assert points[-1]['rig']==sealed[ident]['rig']
            same(v['return_s'],points[-1]['charged_s'])
            if v['status']!='measured':
                assert v['legal']=='False'
                continue
            assert v['legal']=='True' and float(v['return_s'])<=300
            q=photos[ident]
            assert sorted(int(x['view']) for x in q)==[0,3,4]
            same(max(float(x['raw']) for x in q if x['view']!='0'),v['held_raw'])
            same(next(x['display_mse'] for x in q if x['view']=='0'),v['display_mse'])
            if v['fixed']=='True':
                match=evaluate(ref,sealed[ident]['rig'])
                assert (int(v['joint']),int(v['strict']))==(match['match_count'],match['strict_match_count'])
                e=edits[ident]
                assert len(e)==7
                same((sum(float(x['numerator']) for x in e)/sum(float(x['denominator']) for x in e))**.5,v['edit'])
    assert len(starts)==30 and all(len(s)==1 for s in starts.values())
    for name,items in zip(('x-pairs','x-decisions'),paired(d)):
        actual=rows(name)
        assert len(actual)==len(items)
        for a,b in zip(actual,items):
            for k,val in b.items():
                if isinstance(val,(float,np.floating)):
                    same(val,a[k])
                else:
                    assert a[k]==('' if val is None else str(val)),(k,val,a[k])
    print('Verified X inputs, 30 shared starts, 90 arms, 270 checkpoints, 132 material entries and paired decisions.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    if p.parse_args().build:
        export()
    verify()
