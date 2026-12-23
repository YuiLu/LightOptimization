"""Rebuild E38-O counts, matches, paired wins, and lighting agreement from the published receipts.
No Unity, project assets, GPU, unsealed GT, Git network access or raw workspace needed.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from blackbox_e37_o_report import evaluate
from blackbox_e37_o_support import pose_hash


ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'docs/blackbox-e38-o'


def table(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((D/name).read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def same(x,y):
    assert np.isclose(float(x),float(y),rtol=1e-9,atol=1e-13), (x,y)


def checksums():
    index=(D/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    paths=set()
    for line in index:
        sha,name=line.split('  ',1)
        assert not name.startswith('/') and '..' not in Path(name).parts
        assert digest((D/name).read_bytes())==sha,name
        paths.add(name)
    assert paths=={f.relative_to(D).as_posix() for f in D.rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt'}
    for item in table('source-index'):
        assert digest((ROOT/item['path']).read_bytes().replace(b'\r\n',b'\n'))==item['sha256_lf'],item
    print('Checksums:',len(index),'evidence files,',len(table('source-index')),'source files')


def physical():
    config=load('protocol.json')
    assert config['default']=='E31' and set(config['held']).isdisjoint(config['train']+config['added'])
    assert len(table('inputs'))==len(config['roster'])==6
    assert sum(r['cross_O_C']=='equal' for r in table('inputs'))==3
    photos=table('repeat-audit')
    assert len(photos)==48 and all(r['passed']=='True' and float(r['raw_relative_l2'])<=1e-5 and
                                  float(r['log_F_delta'])<=1e-10 for r in photos)
    gates=table('parity')
    assert len(gates)==16 and all(r['status']=='completed_pass' for r in gates)
    assert all(r['passed']=='True' and r['matrix_exact']=='True' for r in table('camera-audit') if r['same_rig']=='True')
    controls=table('first-model')
    assert len(controls)==14 and all(int(r['exact_frames'])==int(r['count']) and int(r['exact_columns'])==int(r['cols'])
                                    and int(r['changed_order'])==int(r['changed_layout'])==0 for r in controls)
    data=zipfile.ZipFile(D/'training-inputs.zip')
    logs=zipfile.ZipFile(D/'solver-receipts.zip')
    ref=zipfile.ZipFile(D/'independent-evaluator.zip')
    truth=json.loads(ref.read('truth.json'))
    for n in (data,logs,ref):
        assert all(not any(x in path for x in config['blind_ids']) for path in n.namelist())
    assert not any(any(s in k for s in ('held','V3','V4','evaluator','truth.json')) for k in data.namelist())
    t=table('paired-trials')
    groups=Counter(r['group'] for r in t)
    assert groups=={'R-O0':4,'R-repeat':4,'R-O1':4,'R-exact':2,'A-O0':30,'A-O1':4,'A-ladder':16,
                    'B-O0':28,'B-continuation':4,'C-O0':4,'C-repeat':4},groups
    assert len(t)==len(set((r['group'],r['id']) for r in t))
    assert len(json.loads(ref.read('selection.json'))['blocked'])+groups['A-ladder']==24
    labels={'R-O0':'R/O0','R-repeat':'R/O0-repeat','R-O1':'R/O1'}
    views=table('endpoint-images')
    edits=table('edit-response')
    lamps=table('physical-errors')
    checkpoints=table('budget-checkpoints')
    assert len(views)==6*len(t)
    assert len(edits)==(30+4+4)*14
    assert len(table('common-budget'))==22*4
    assert len(table('direction-probes'))>=8*56+28*4
    assert len(table('single-light'))==28 and len(table('spectrum'))==8*2*28
    assert len(table('matched-step'))==4*2*3 and len(table('view-weak'))==24
    for item in table('inputs'):
        assert digest(ref.read('pools/'+item['case']+'.csv'))==item['pool_sha256']
    for item in table('stall-ledger'):
        assert int(item['images'])<=1000 and float(item['total_s'])<=60
    for r in t:
        group,ident=r['group'],r['id']
        path=labels.get(group,'blind/'+group)
        job=next(i for i in json.loads(data.read(path+'.json'))['tasks'] if i['id']==ident)
        assert job['views']==([0,5,6] if group.startswith('C-') else [0])
        target=data.read(path.split('/')[0]+'/targets/'+job['case_id']+'.rgb')
        assert digest(target)==job['target_hash']==r['target_sha256']
        path+='/'+ident+'/'
        result=json.loads(logs.read(path+'result.json'))
        assert 0<result['lm_time']<=300 and result['total_cameras']==result['hard_cameras']+result['off_cameras']
        assert result['camera_ids']==job['views']
        def matching(items):
            return [q for q in items if q['group']==group and q['id']==ident]
        frames=matching(views)
        gt=truth[r['case']]
        assert pose_hash(job['rig'])==r['initial_sha256']
        for terminal in ('initial','final'):
            assert pose_hash(result[terminal])==result[terminal+'_hash']==r[terminal+'_sha256']
            metrics=evaluate(gt,result[terminal])
            assert metrics['match_count']==int(r[terminal+'_joint']) and metrics['strict_match_count']==int(r[terminal+'_strict'])
            errors=[x for x in matching(lamps) if x['stage']==terminal]
            assert len(errors)==len(gt)
            for j,m in enumerate(errors):
                same(m['cm'],metrics['position_cm'][j])
                same(m['relative_I'],metrics['relative_I'][j])
            obs=[q for q in frames if q['stage']==terminal]
            assert {q['view'] for q in obs}=={'0','3','4'}
            for q in obs:
                same(q['raw'],np.sqrt(float(q['raw_sse'])/float(q['raw_energy'])))
            same(r[terminal+'_worst_raw'],max(float(q['raw']) for q in obs if q['view']!='0'))
            same(r[terminal+'_F'],result[terminal+'_F'])
        score=list(csv.DictReader(io.StringIO(logs.read(path+'scores.csv').decode('utf-8-sig'))))
        best=[q for q in score if q['new_incumbent']=='1']
        assert all(float(x['F'])>float(y['F']) for x,y in zip(best,best[1:]))
        same(best[-1]['F'],r['final_F'])
        assert {int(i['budget_s']) for i in matching(checkpoints) if i['scope']=='refine'}=={60,120,300}
        if r['edit_nrmse']:
            e=matching(edits)
            assert len(e)==14
            same(r['edit_nrmse'],np.sqrt(sum(float(x['error_sq']) for x in e)/sum(float(x['signal_sq']) for x in e)))
    pairs=table('view-pairs')
    assert len(pairs)==4 and all(r['same_start']=='True' for r in pairs)
    for item in pairs:
        x,y=map(float,(item['final_worst_raw_one'],item['final_worst_raw_three']))
        assert int(item['severe'])==int(y>x*1.25 and y-x>.005)
        same(item['raw_gain'],(x-y)/x)
    for scene in ('room','complex'):
        def summary(group,suffix=''):
            sel=[r for r in t if r['group']==group and r['scene']==scene and r['id'].endswith(suffix)]
            return str(sum(int(r['final_joint'])==int(r['k']) for r in sel))+'/'+str(len(sel))
        print(scene,dict([('N'+str(n),summary('A-O0','N'+str(n))) for n in range(1,6)]+
                         [(q,summary(q)) for q in ('A-ladder','B-O0','B-continuation','C-O0')]))
    print('Three views: worst held Raw wins',sum(float(i['raw_gain'])>0 for i in pairs),
          'edit wins',sum(float(i['edit_nrmse_three'])<float(i['edit_nrmse_one']) for i in pairs))
    for c in (data,logs,ref):
        c.close()
    print('Verified',len(t),'sealed trials and',len(edits),'held dimming responses')


def al():
    cfg=load('protocol.json')
    a=cfg['AL']
    root='autolight/'
    main=table(root+'replication')
    fits=table(root+'ablations')
    assert len(main)==16 and len(fits)==72
    raw=main+fits
    def choice(v,k,x,p):
        return f"{v}-{k}-xi{x}-phi{p}"
    expected={choice(v,k,x,p) for v in a['views'] for k in a['targets']
              for x,p in ([(3,v0) for v0 in (2,4,8,'off')]+([(xx,4) for xx in (1,2,4)] if k=='gt' else []))}
    assert {t['id'] for t in raw}==expected and len(expected)==88
    assert {r['name'] for r in table(root+'capture-audit')}==set(a['views'])
    for item in table(root+'capture-audit'):
        assert float(item['angular_coverage'])>=.99 and max(float(item[q]) for q in ('main_back','local_back'))<=.002
        assert int(item['surface_points'])==a['samples']==10000 and int(item['basis_views']) in (541,544)
    adapted=table(root+'paired-90')
    assert len(adapted)==len({r['id'] for r in adapted})==90
    assert len(table(root+'material-transfer'))==132
    for n in cfg['blind_ids']:
        assert {(r['method'],r['condition']) for r in adapted if r['blind_id']==n}==(
               {(m,'A/A') for m in a['models']}|{(m,c) for m in ('O7-1','AL7-1') for c in a['materials']})
    for r in adapted:
        assert not set(r['fit_views'].split(';')).intersection(r['held_views'].split(';'))
        assert len(r['fit_views'].split(';'))==(3 if r['method'].endswith('3') else 1)
        assert int(r['cap_s'])==300 and r['input']=='display'
        if r['status']=='blocked':
            assert r['opened']=='False' and not any(r[k] for k in ('legal','total_s','held_raw','edit'))
    terms=table(root+'agreement-terms')
    deployed=table(root+'native-deployments')
    trace={}
    for line in (D/root/'cycle-trace.jsonl').read_bytes().splitlines():
        q=json.loads(line)
        trace.setdefault(q.pop('id'),[]).append(q)
    score_count=0
    with zipfile.ZipFile(D/root/'receipts.zip') as z:
        for r in raw:
            ident=r['id']
            if r['status']=='blocked':
                assert ident not in trace and r['reason'] and not r['eta'] and not r['optimizer_s']
                continue
            assert r['status'].startswith('measured'),(ident,r['status'])
            score_count+=1
            base='returns/'+ident+'/'
            lock=json.loads(z.read(base+'lock.json'))
            sol=json.loads(z.read(base+'solution.json'))
            receipt=z.read(base+'cycles.jsonl')
            assert digest(receipt)==r['cycle_sha256']==sol['cycles_sha256']
            points=[json.loads(v) for v in receipt.splitlines()]
            assert points==trace[ident]
            assert points[0]['stage']=='lower_envelope' and points[1]['rig']['local']==[]
            assert points[-1]['stage']=='export' and points[-2]['stage']=='final_refine'
            assert points[-1]['rig']['local']==sol['local'] and len(sol['local'])==int(r['return_lights'])
            assert all(i['elapsed']<=j['elapsed'] for i,j in zip(points,points[1:]))
            same(sum(float(r[s+'_s']) for s in ('refine','insert','reduction','control')),r['optimizer_s'])
            assert sum(t['added'] for t in points if t['stage']=='insert')==int(r['inserted'])
            assert sum(t['stage']=='cycle' for t in points)==int(r['cycles'])<=4
            assert lock['cutoff_s'] is None and lock['kind']==r['target'] and lock['name']==r['view']
            same(lock['settings']['xi'],r['xi'])
            if r['phi']=='off':
                assert lock['settings']['phi'] is None
            else:
                same(lock['settings']['phi'],r['phi'])
            assert lock['settings']['mu']==.05
            frames=[t for t in deployed if t['id']==ident]
            assert len(frames)==1+int(r['held_views'])
            assert len([t for t in frames if t['role']=='fit'])==1
            if r['group']=='primary' and r['target']=='gt':
                assert {t['view'] for t in frames if t['role']=='held'}=={r['view'].split('-')[0]+'-'+str(i) for i in (3,4)}
            for t in frames:
                if t['role']=='fit':
                    same(r['display_mse'],t['display_mse'])
                    assert abs(float(t['display_npy_mse'])-float(t['display_mse']))<5e-8
                vals=[]
                for kind,count in [('coverage',int(r['gt_lights'])),('precision',len(sol['local']))]:
                    lights=[i for i in terms if (i['id'],i['view'],i['kind'])==(ident,t['view'],kind)]
                    assert len(lights)==count
                    part=[]
                    for j in lights:
                        if float(j['denominator'])>0:
                            value=1-float(j['numerator'])/float(j['denominator'])
                            same(value,j['agreement'])
                            part.append(value)
                        else:
                            assert not j['agreement']
                    if count and len(part)==count:
                        same(np.mean(part),t[kind])
                        vals.append(np.mean(part))
                    else:
                        assert not t[kind] and not t['eta']
                if len(vals)==2:
                    c,p=vals
                    same(2*c*p/(c+p) if c+p else 0,t['eta'])
    print('AL-Full',score_count,'measured of 88,',len(deployed),'views,',len(terms),'per-lamp terms')
    print('P0-X',Counter(r['status'] for r in adapted))
    gates=load('gates.json')
    assert gates['default']=='E31' and gates['preregistered']==cfg['gate']
    assert gates['physical']['N3_passes']==sum(r['group']=='A-O0' and r['id'].endswith('-N3') and r['final_joint']=='7'
                                                for r in table('paired-trials'))
    assert len(table('model-comparison'))==36
    if not all(r['status'].startswith('measured') for r in raw):
        assert gates['replication']=='partial' and gates['route_winner'] is None


def decisions(rows):
    """Eligibility requires six valid GT pairs, both scenes, the median and severe-degradation checks."""
    good=[r for r in rows if r['valid'] and r['base']>r['noise']*3]
    if len(good)!=6 or len({r['id'] for r in good})!=6:
        return 'unknown'
    rel=np.array([(r['base']-r['test'])/r['base'] for r in good])
    scenes={r['scene'] for r in good if r['test']<r['base']}
    severe=any(r['raw_new']>r['raw_old']*1.25 and r['raw_new']-r['raw_old']>.005 for r in good)
    return 'pass' if (rel>0).sum()>=4 and len(scenes)==2 and np.median(rel)>=.15 and not severe else 'fail'


def test_thresholds():
    rows=[dict(id=j,scene=j//3,base=1.,test=.8 if j<4 else 1.,noise=0.,valid=True,raw_new=.02,raw_old=.02) for j in range(6)]
    assert decisions(rows)=='pass' and decisions(rows[:5])=='unknown'
    assert decisions(rows[1:]+[dict(rows[0],valid=False)])=='unknown'
    assert decisions(rows[1:]+[dict(rows[0],raw_new=.03)])=='fail'
    assert decisions(rows[1:]+[dict(rows[0],test=1.)])=='fail'
    assert decisions([dict(r,test=.9) for r in rows])=='fail'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-only',action='store_true')
    p.add_argument('--no-checksums',action='store_true')
    args=p.parse_args()
    if not args.no_checksums:
        checksums()
    physical()
    test_thresholds()
    if not args.native_only:
        al()
