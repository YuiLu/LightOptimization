"""Post-hoc paired A/A and material contrasts. No solver feedback, no new independent GTs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'docs/blackbox-e38-o/autolight'
DEPLOY=ROOT/'tmp/e38-o/x/evaluator/deploy'
GT=[s+'-x'+str(i) for s in ('room','complex') for i in range(1,4)]


def read(name):
    with (A/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def check_or_write(name,rows,build):
    if build:
        with (A/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    cached=read(name)
    assert len(cached)==len(rows)
    for row,stored in zip(rows,cached,strict=True):
        assert row.keys()==stored.keys()
        for k,x in row.items():
            if isinstance(x,(float,np.floating)):
                assert np.isclose(float(stored[k]),x,atol=1e-10,rtol=1e-9),(name,k,x,stored[k])
            else:
                assert stored[k]==str(x),(name,k,x,stored[k])


def response(folder,slots):
    def image(name):
        return np.fromfile(folder/(name+'.rgb'),'<f4').reshape(3,256*448*3)[1:].astype(float)
    full=image('full')
    return full,np.stack([full-image('dim'+str(i)) for i in slots])


def cancellation(fixed,edits,build):
    if build:
        rows=[]
        for name,r in fixed.items():
            ref,pred=r['blind_id'],r['condition'][-1]
            x,p=response(DEPLOY/(name+'-'+pred),[i['slot'] for i in edits[name]])
            y,q=response(DEPLOY/(ref+'-ref-'+pred),range(1,8))
            for j,view in enumerate((3,4)):
                e=p[:,j]-q[:,j]
                g=e@e.T
                residual=x[j]-y[j]
                rows.append(dict(id=name,view=view,dim_energy=np.trace(g),combined_energy=np.sum(g),
                     remaining=np.sum(g)/np.trace(g),closure=np.linalg.norm(residual-2*e.sum(0))/np.linalg.norm(residual),
                     gram_upper=json.dumps(g[np.triu_indices(7)].tolist(),separators=(',',':'))))
        check_or_write('x-cancellation',rows,True)
    rows=read('x-cancellation')
    assert len(rows)==2*len(fixed)
    output={}
    for key,arm in fixed.items():
        rr=[r for r in rows if r['id']==key]
        assert [v['view'] for v in rr]==['3','4']
        total=np.zeros((7,7))
        for r in rr:
            g=np.zeros_like(total)
            g[np.triu_indices(7)]=json.loads(r['gram_upper'])
            g+=np.triu(g,1).T
            assert np.linalg.eigvalsh(g).min()>=-1e-8
            for k,v in [('dim_energy',np.trace(g)),('combined_energy',g.sum()),('remaining',g.sum()/np.trace(g))]:
                assert np.isclose(float(r[k]),v,rtol=1e-9,atol=1e-10)
            total+=g
        assert np.allclose(np.diag(total),[float(v['numerator']) for v in edits[key]],rtol=2e-7,atol=1e-9)
        assert np.isclose(np.sqrt(np.trace(total)/sum(float(v['denominator']) for v in edits[key])),float(arm['edit']))
        output[key]=total.sum()/np.trace(total)
    print('Verified',len(rows),'camera Grams. Max relative closure',max(float(r['closure']) for r in rows))
    return output


def verify_shared():
    frozen={r['name']:r for r in read('capture-audit')}
    rerun=read('shared-host')
    assert len(rerun)==len(frozen)==8 and {r['name'] for r in rerun}==set(frozen)
    for row in rerun:
        reference=frozen[row['name']]
        exact=all(len(row[k])==64 and row[k]==reference[k]
                  for k in ('geometry_sha','camera_sha','gt_display_sha'))
        assert exact and row['exact']==str(exact),row['name']
    print('Verified',len(rerun),'shared Unity cameras, meshes and targets')


def main(build):
    verify_shared()
    rows=read('paired-90')
    assert len(rows)==90
    fixed={r['id']:r for r in rows if r['fixed']=='True'}
    assert len(fixed)==72 and all(r['status']=='measured' and r['legal']=='True' for r in fixed.values())
    es=read('x-edits')
    edits={k:sorted([e for e in es if e['id']==k and e['stage']=='final' and e['material']==v['condition'][-1]],
                    key=lambda r:int(r['lamp'])) for k,v in fixed.items()}
    for key,e in edits.items():
        assert [int(r['lamp']) for r in e]==list(range(1,8)) and sorted(int(r['slot']) for r in e)==list(range(1,8))
    ratios=cancellation(fixed,edits,build)
    table=[]; individual=[]
    for c,n in [('AA',1),('AA',3),('BB',1),('CC',1),('BA',1),('CA',1)]:
        pairs=[]
        for name in GT:
            al,o=[fixed[f'{name}-{method}7-{n}-{c}'] for method in ['AL','O']]
            for field in ['blind_id','condition','target_sha256','start_sha256','fit_views','held_views','cap_s','prefix_cameras']:
                assert al[field] and al[field]==o[field],(name,field)
            pairs.append((al,o))
            individual.append(dict(condition=c,views=n,gt=name,AL=al['id'],O=o['id'],
                remaining_AL=ratios[al['id']],remaining_O=ratios[o['id']],
                display_lower='AL' if float(al['display_mse'])<float(o['display_mse']) else 'O',
                edit_lower='AL' if float(al['edit'])<float(o['edit']) else 'O',
                held_lower='AL' if float(al['held_raw'])<float(o['held_raw']) else 'O'))
        for key in ['display_mse','v0_raw','held_raw','edit','neutral_worst','joint','total_s']+(['transfer','insert'] if c=='AA' else []):
            a,b=np.asarray([[float(item[key]) for item in pair] for pair in pairs]).T
            gain=(b-a) if key!='joint' else (a-b)
            table.append(dict(condition=c,views=n,metric=key,n=len(pairs),AL_better=int(sum(gain>0)),
                        O_better=int(sum(gain<0)),equal=int(sum(gain==0)),AL_median=np.median(a),O_median=np.median(b),
                        AL_relative_decrease=np.median(1-a/b) if key!='joint' else '',
                        O_relative_decrease=np.median(1-b/a) if key!='joint' else ''))
    check_or_write('x-tradeoffs',table,build)
    check_or_write('x-ranking',individual,build)
    print('Verified',len(individual),'paired contrasts in',len(GT),'independent rigs and',len(table),'summaries')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true',help='requires local sealed Unity renders')
    main(p.parse_args().build)
