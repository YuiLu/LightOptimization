"""Self-contained offline audit. Run from a fresh checkout.
Only Python 3.10+ and NumPy required. All evidence comes from committed receipts.
"""
import io,sys,csv,json,zipfile
from pathlib import Path
import numpy as np

from e39_replay import ROOT,D,A,sha,rows,read,SPEC,SOURCE
from e39_analysis import pair_statistics,summarize,decisions,transfer_summary,slots,lamp_metrics
from e39_metrics import unpack,error_gram,similarity,score,code,best,PERM
from blackbox_e37_o_report import evaluate


def close(a,b):
    return bool(np.isclose(float(a),float(b),rtol=1e-7,atol=1e-11))


def check_rows(path,items):
    old=rows(D/path)
    for a,b in zip(old,items,strict=True):
        assert set(a)==set(b)
        for key,v in b.items():
            if isinstance(v,(float,np.floating)):
                assert close(a[key],v),(path,key,a[key],v)
            else: assert a[key]==('' if v is None else str(v)),(path,key,a[key],v)


def hashes():
    files=set()
    for line in (D/'hashes.txt').read_text(encoding='utf8').splitlines():
        h,k=line.split('  ',1)
        assert (D/k).resolve().is_relative_to(D)
        assert h==sha((D/k).read_bytes()),k
        files.add(k)
    assert files=={p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file() and p.name!='hashes.txt'}
    spec=read(D/'protocol.json')
    assert spec['baseline']==SOURCE and spec['spec_sha256']==SPEC
    assert spec['e38_lock']==sha((A/'x-lock.json').read_bytes())
    for r in rows(D/'source-index.csv'):
        assert r['sha256_lf']==sha((ROOT/r['file']).read_bytes().replace(b'\r\n',b'\n')),r
    for k,h in {**read(A/'x-lock.json')['sources'],**spec['code']}.items():
        assert h==sha((ROOT/'mvp'/k).read_bytes().replace(b'\r\n',b'\n')),k
    print('Verified',len(files),'evidence files and locked sources')


def replay():
    fixed={r['id']:r for r in rows(A/'paired-90.csv') if r['fixed']=='True'}
    table={r['id']:r for r in rows(D/'replay/matching.csv')}
    maps={(r['id'],int(r['view'])):unpack(r) for r in rows(D/'replay/response-gram.csv')}
    previous={(r['id'],int(r['view'])):np.asarray(json.loads(r['gram_upper'])) for r in rows(A/'x-cancellation.csv')}
    norms={(r['id'],int(r['view']),r['side'],int(r['lamp'])):float(r['norm'])/2
           for r in rows(A/'x-coverage.csv') if r['stage']=='final'}
    bounds={r['id']:r for r in rows(D/'replay/bounds.csv')}
    assert len(fixed)==72 and fixed.keys()==table.keys()==bounds.keys()
    with zipfile.ZipFile(A/'x-evaluator.zip') as z:
        orig={v['id']:v for v in json.loads(z.read('sealed-90.json')) if v['fixed']}
        for key,r in fixed.items():
            entry=table[key]
            assert entry['old_sha']==entry['new_sha']==r['raw_sha256']
            assert close(entry['E_geo'],r['edit']) and close(entry['held_raw'],r['held_raw'])
            gt=json.loads(z.read('reference/'+r['blind_id']+'.json'))['lamps']
            geo=slots(entry,'geo')
            assert code(evaluate(gt,orig[key]['rig'])['estimate_slots'])==entry['geo']
            g=[];p=[];w=[]
            for v in [3,4]:
                m=maps[key,v]
                delta=error_gram(m,geo)
                g.append([norms[key,v,'gt',j+1] for j in range(7)])
                p.append([norms[key,v,'return',int(geo[j])+1] for j in range(7)])
                w.append(delta)
                assert np.allclose(delta[np.triu_indices(7)],previous[key,v],atol=5e-9,rtol=1e-7)
                assert np.allclose(np.diag(m[0]),np.square(g[-1])) and np.allclose(np.diag(m[1])[geo],np.square(p[-1]))
            g,p,w=map(np.asarray,(g,p,w))
            total=w.sum(0)
            i,j=np.argsort(-total.diagonal())[:2]
            if np.linalg.norm(g[:,i])<np.linalg.norm(g[:,j]): i,j=j,i
            d=(g*g).sum()
            u=p[:,i]+g[:,j]
            b=np.sqrt(np.maximum(0,w[:,i,i]+w[:,j,j]+2*w[:,i,j]))
            upper=np.sqrt((total.trace()-total[i,i]-total[j,j]+(u**2+(u+b)**2).sum())/d)
            lower=np.sqrt(((p[:,PERM]-g[:,None,:])**2).sum((0,2)).min()/d)
            swap=geo.copy()
            swap[[i,j]]=geo[[j,i]]
            actual=score(maps[key,3]+maps[key,4],swap)
            assert lower<=float(entry['E_best'])+1e-8 and actual<=upper+1e-8
            for k,v in [('upper',upper),('lower',lower),('actual',actual)]: assert close(bounds[key][k],v)
    print('Replayed 72 hashes and edits, 144 archived error Grams and 72 bound tests')


def sealed():
    contract=read(D/'protocol.json')
    lock=read(D/'risk-freeze.json')
    choice=rows(D/'risk-blind.csv')
    limits=contract['noise']
    assert sha((D/'risk-blind.csv').read_bytes())==lock['scores']
    comps={(r['id'],int(r['view'])):r for r in rows(D/'risk-components.csv')}
    assert len(comps)==96
    with zipfile.ZipFile(D/'solver.zip') as z:
        assert sha(z.read('sealed.json'))==lock['returns']
        returns=json.loads(z.read('sealed.json'))
        assert returns['utc']<=lock['utc']
        frozen={r['id']:r for r in returns['results']}
        assert len(choice)==len(frozen)==48 and sum(int(v['cameras']) for v in choice)==768
        targets={v['id']:v for v in rows(D/'paired-48.csv')}
        costs={v['id']:v for v in rows(D/'cost.csv')}
        assert set(costs)==set(targets)==set(frozen)
        assert sum(float(x['seconds']) for x in costs.values())<=4*3600
        for r in rows(D/'inputs.csv'):
            k=r['key']
            n=int(r['views'])
            assert frozen[f'{k}-O7-{n}']['target_sha']==r['display_sha']
            for vid,h in zip((0,5,6)[:n],r['sample_indices'].split(','),strict=True):
                tag=k.split('-')[0]+'-'+str(vid)
                data=z.read('cameras/'+tag+'/samples.i32')
                assert len(set(np.frombuffer(data,'<i4')))==10000
                assert h==sha(data)==contract['views'][tag]['samples_sha']
        for k in contract['order']:
            start=z.read('starts/'+k+'.json')
            assert all(r['start_sha']==sha(start) for r in frozen.values() if r['key']==k)
            for n in (1,3):
                a,o=[frozen[k+'-'+m+'-'+str(n)] for m in ('AL7','O7')]
                assert a['target_sha']==o['target_sha']
                assert a['prefix']==o['prefix'] and a['prefix']['faces']==60000*n
        for v in choice:
            ident=v['id']
            r=frozen[ident]
            assert r['rig']==r['checkpoints']['300']['rig']
            assert r['total_s']<=300 and all(a['seconds']<=int(k) for k,a in r['checkpoints'].items())
            assert int(v['cameras'])==8*r['n']
            c=costs[ident]
            assert close(c['seconds'],r['total_s']) and c['stop']==r['stop']
            assert int(c['native_cameras'])==r['total_cameras'] and int(c['faces'])==60000*r['n']
            assert c['warning_cameras']==v['cameras'] and close(c['warning_s'],v['native_s'])
            assert close(c['compute_s'],v['compute_s'])
            gram=np.asarray(json.loads(v['gram']))
            parts=[comps[ident,x] for x in [0,5,6][:r['n']]]
            mats=[np.asarray(json.loads(part['gram'])) for part in parts]
            assert np.allclose(sum(mats),gram,rtol=1.e-9,atol=1.e-8)
            assert close(v['mse'],float(parts[0]['mse_sse'])/(3*int(parts[0]['pixels'])))
            assert close(v['share'],np.diag(mats[0]).max()/np.trace(mats[0]))
            assert np.linalg.eigvalsh(gram).min()>=-1.e-7
            score0,i,j,norm=similarity(gram)
            if min(norm)<=limits['d_noise']: assert v['abstain']=='weak'
            else: assert close(v['score'],score0) and v['pair']==code([i,j])
            assert targets[ident]['start']==r['start_sha']
            if r['method']=='O7':
                native=json.loads(z.read('solve/'+ident+'/result.json'))
                assert native['target_hash']==r['target_sha'] and int(native['total_cameras'])+r['prefix']['train_cameras']==r['total_cameras']
                assert np.allclose([[l['p'][j] for j in 'xyz']+[l['intensity']] for l in native['initial']],
                                   [[l['p'][j] for j in 'xyz']+[l['intensity']] for l in json.loads(z.read('starts/'+r['key']+'.json'))['rig']],atol=1.e-5)
            else:
                rec=json.loads(z.read('estimates/'+ident+'/solution.json'))
                assert rec['target_sha']==r['target_sha'] and close(rec['charged_s'],r['total_s'])
        for a,b in zip(choice[::2],choice[1::2],strict=True):
            assert a['key']==b['key'] and a['n']==b['n']
            for src,name in [('mse','mse_pick'),('score','risk_pick'),('share','share_pick')]:
                tol=limits['score_noise'] if src=='score' else 1.e-12
                if not a[src] or not b[src]: expected='abstain'
                elif abs(float(a[src])-float(b[src]))<=tol: expected='tie'
                else: expected='AL7' if float(a[src])<float(b[src]) else 'O7'
                assert a[name]==b[name]==expected
    with zipfile.ZipFile(D/'evaluation.zip') as z:
        assert sha(z.read('rigs.json'))==contract['gt_hash']
        assert sha(z.read('import.json'))==contract['assets']
        prep=json.loads(z.read('lock.json'))
        assert prep['protocol']==sha((D/'protocol.json').read_bytes()) and prep['utc']<returns['utc']
        for s in contract['profiles']:
            bits=z.read('masks/'+s+'.bits')
            assert sha(bits)==contract['views'][s]['mask']
            assert np.all(np.unpackbits(np.frombuffer(bits,'u1')).reshape(2,-1).sum(1)>10)
        truth=json.loads(z.read('rigs.json'))
        assert len(truth)==12
        for r in rows(D/'matching.csv'):
            ev=evaluate(truth[r['key']]['rig'],frozen[r['id']]['rig'])
            assert code(ev['estimate_slots'])==r['geo'] and ev['match_count']==int(r['physical'])
        for r in rows(D/'transfer.csv'):
            assert close(max(float(r['V3']),float(r['V4'])),r['worst'])
            assert close(targets[r['id']][r['material']],r['worst'])
            if r['material'] in 'ABC':
                for field in ('E_geo','E_train','E_best'):
                    assert close(float(r[field])-float(targets[r['id']][field]),r[field+'_delta'])
    print('Verified starts, checkpoints, selections, costs and frozen evaluations')


def verify_lm():
    table=rows(D/'lm-step.csv')
    matrices=read(D/'lm-models.json')
    cases=sorted({r['case'] for r in table})
    assert len(table)==72 and len(matrices)==24 and len(cases)==8
    def coords(rig):
        a=np.array([[l['p'][k] for k in 'xyz']+[l['intensity']] for l in rig],dtype=np.float32).astype(float)
        a[:,3]=np.log(a[:,3])
        return a.ravel()
    unit=np.tile([.01,.01,.01,.05],7)
    with zipfile.ZipFile(D/'probes.zip') as z:
        plans={r['id']:r for r in json.loads(z.read('P1/plans.json'))}
        assert len(plans)==72
        for key in cases:
            models={m:matrices[key+'-'+m] for m in ('C3','H1','proxy')}
            center=coords(models['C3']['center'])
            norms={}
            for m in ('C3','H1'):
                raw=z.read('P1/native/'+key+'-'+m+'/first-model.csv').decode().splitlines()
                gram=np.fromstring(raw[0],sep=';').reshape(28,28)
                assert np.allclose(gram,models[m]['gram'],atol=1.e-8,rtol=1.e-5)
                assert np.allclose(np.fromstring(raw[1],sep=';'),models[m]['gradient'],atol=1.e-6)
            for m,r in models.items():
                assert np.array_equal(center,coords(r['center']))
                g,b,span=map(np.array,(r['gram'],r['gradient'],r['span']))
                assert np.allclose(g,g.T)
                diag=np.diag(g).reshape(7,4).max(axis=1)
                scale=np.maximum(max(1.e-10,1.e-6*diag.max()),diag).repeat(4)
                u=(np.linalg.solve(g+.002*np.diag(scale),-b)*span).reshape(7,4)
                u[:,:3]*=np.minimum(1,.24/np.maximum(1.e-30,np.linalg.norm(u[:,:3],axis=1,keepdims=True)))
                u[:,3]=u[:,3].clip(-.28,.28)
                assert np.allclose(u.ravel(),r['step'],atol=1.e-10)
                norms[m]=np.linalg.norm(u.ravel()/unit)
            for k in (.5,1.,2.):
                trials=[r for r in table if r['case']==key and float(r['scale'])==k]
                assert len(trials)==3 and {r['method'] for r in trials}==models.keys()
                for q in trials:
                    m=q['method']
                    target=k*min(norms.values())
                    assert close(q['length'],target) and close(q['initial_norm'],norms[m])
                    plan=plans[q['id']]
                    assert plan['rig']==json.loads(q['rig'])
                    gap=coords(plan['rig'])-center
                    assert close(np.linalg.norm(gap/unit),q['actual_length'])
                    assert np.allclose(gap,np.array(models[m]['step'])*target/norms[m],atol=1.e-6)
                    assert close(q['F_before'],trials[0]['F_before'])
                    assert close(q['F_before'],models[m]['residual_ss'])
                    legal=q['legal']=='True'
                    if legal:
                        assert close(q['gain'],float(q['F_before'])-float(q['F_after']))
                    assert (q['accepted']=='True')==(legal and float(q['gain'])>3.e-12)
    print('Verified 24 fixed-center LM systems and 72 equal-length attempts')


def verify():
    hashes()
    replay()
    sealed()
    from e39_release import lm_summary
    has_lm=(D/'lm-step.csv').is_file()
    if has_lm:
        verify_lm()
        check_rows('lm-summary.csv',lm_summary())
    roster=rows(D/'manifest.csv')
    assert len(roster)==len({r['id'] for r in roster})==200+72*has_lm
    assert all(r['protocol_sha']==sha((D/'protocol.json').read_bytes()) for r in roster)
    assert {r['id'] for r in roster if r['phase']=='P0-V'}=={r['id'] for r in rows(D/'paired-48.csv')}
    assert len(rows(D/'material-forward.csv'))==728
    mapping={(r['id'],r['material']):r for r in rows(D/'matching.csv')}
    for (ident,material),r in mapping.items():
        assert all(r[k]==mapping[ident,'A'][k] for k in ('geo','train'))
    estimate,contrasts=pair_statistics()
    check_rows('risk-eval.csv',estimate)
    stats=summarize(estimate)
    check_rows('risk-summary.csv',stats)
    check_rows('contrasts.csv',contrasts)
    check_rows('contrast-summary.csv',transfer_summary(contrasts))
    assert decisions(estimate,stats)==read(D/'gates.json')
    for subdir in ('','replay/'):
        lamps,groups=lamp_metrics(subdir,read(D/'protocol.json')['noise'])
        check_rows(subdir+'edit-errors.csv',lamps)
        check_rows(subdir+'groups.csv',groups)
    for row in rows(D/'material-forward.csv'):
        if float(row['reference_ss'])>0:
            assert close(row['linear_rel'],np.sqrt(float(row['sse'])/float(row['reference_ss'])))
        assert close(row['display_mse'],float(row['display_sse'])/3/int(row['count']))
    assert len(rows(D/'main-light.csv'))==24
    print('Verified risk outcomes, contrasts, three mappings, material errors, main light roster and gates')


if __name__=='__main__':
    verify()
