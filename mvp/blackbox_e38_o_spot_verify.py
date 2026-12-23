"""Offline verification and compact export of P1-S. Never publish private targets or RGB files."""
import argparse
import csv
import io
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'docs/blackbox-e38-o'
TEMP=ROOT/'tmp/e32-o/native/e38-p1s'
NAMES=('OR-double-spot-color-live','OR-room-color-48D-live','U-A-35001-B-U0','U-35017-B-U0')
COLD=('cold','cold-canonical','cold-fixed')
PAIR='paired-fixed'


def records(buf):
    return list(csv.DictReader(io.StringIO(buf.decode('utf-8-sig'))))


def export():
    # Explicit positive allowlist. Native frame bytes are identified by digest only.
    files=['result.json','scene.json','e32-target-repeat.csv','observation-cameras.csv','branch-trace.csv',
           'frozen-render-inputs.json','e32-initial-errors.csv','layout-audit.csv','checkpoints.csv']
    common=['e37-center.txt','e37-columns.txt','e37-model.txt','e37-gt-log.csv']
    def put(p):
        raw=p.read_bytes()
        assert p.suffix in ('.csv','.txt','.json') and b':\\' not in raw and b'Users/' not in raw,p
        q=zipfile.ZipInfo(p.relative_to(TEMP).as_posix())
        out.writestr(q,raw,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(D/'spot-receipts.zip','w') as out:
        for stage in (*COLD,PAIR,'outer'):
            runs=['O0','repeat'] if stage in COLD else ['O0','O1'] if stage==PAIR else ['']
            for task in runs:
                root=TEMP/stage/task
                for name in ['sources.json','job.json','process.json']:
                    put(root/name)
                for key in (NAMES[:2] if stage in COLD else NAMES):
                    folder=root/'arms'/key
                    for name in files+([] if stage=='outer' else common):
                        put(folder/name)
                    if stage in COLD:
                        put(folder/'e38-frames.csv')
                    if stage not in ('cold','outer'):
                        put(folder/'e38-calibration.txt')
                    if stage=='outer':
                        put(folder/'e33-unfreeze.csv')


def emit(name,rows,build):
    if build:
        with (D/name).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    old=records((D/name).read_bytes())
    for row,r in zip(rows,old,strict=True):
        assert row.keys()==r.keys()
        for k,v in row.items():
            if isinstance(v,(float,np.floating)):
                assert np.isclose(v,float(r[k]),rtol=1e-8,atol=1e-12),(name,k,v,r[k])
            else:
                assert str(v)==r[k],(name,k,v,r[k])


def physical(case,scene,final):
    """E35/E36 same-type maximum qualifying assignment, with a deterministic distance tie break."""
    lamps=case['active']
    types=[i in case['e28Spots'] for i in lamps]
    assert scene['lamps']==7 and case['e28Colors']==['colored']*7
    span=np.array([scene['boundsMax'][k]-scene['boundsMin'][k] for k in 'xyz'])
    def arrays(q):
        x=np.array(q)
        points=x[:28].reshape(7,4)[lamps]
        uv=x[28:42].reshape(7,2)[lamps]*6
        spots=np.zeros((len(lamps),5))
        for i,lamp in enumerate(lamps):
            if types[i]:
                j=42+5*case['e28Spots'].index(lamp)
                spots[i]=x[j:j+5]
        return points[:,:3]*span,points[:,3]*np.log(9/.055),uv,spots[:,:3],spots[:,3:]*[80,98]
    a,b,c,d,e=arrays(final)
    p,q,r,s,t=arrays(case['truth'])
    metrics=dict(cm=100*np.linalg.norm(a[:,None]-p,axis=2),I_rel=np.abs(np.expm1(b[:,None]-q)),
                 chroma=np.max(np.abs(c[:,None]-r),axis=2),
                 direction_deg=np.degrees(np.arctan2(np.linalg.norm(np.cross(d[:,None],s),axis=2),d@s.T)),
                 aperture_deg=np.max(np.abs(e[:,None]-t),axis=2))
    good=np.logical_and.reduce([m<=threshold for m,threshold in zip(metrics.values(),[5,.05,.05,3,3],strict=True)])
    ii=np.arange(len(lamps))
    choices=[p for p in itertools.permutations(ii) if all(types[i]==types[j] for i,j in enumerate(p))]
    best=min(choices,key=lambda p:(-int(good[ii,p].sum()),float(metrics['cm'][ii,p].sum()),p))
    return [dict(slot=lamps[i]+1,truth=lamps[j]+1,kind='Spot' if types[i] else 'Point',
                 passed=bool(good[i,j]),**{k:v[i,j] for k,v in metrics.items()}) for i,j in enumerate(best)]


def cold(z):
    rows=[]
    for stage in COLD:
        paths=[stage+'/'+run+'/' for run in ('O0','repeat')]
        proc=[json.loads(z.read(p+'process.json')) for p in paths]
        assert all(not v['return_code'] for v in proc)
        assert proc[0]['assemblies']==proc[1]['assemblies'] and len(proc[0]['assemblies'])>=2
        assert all(z.read(paths[0]+k)==z.read(paths[1]+k) for k in ('sources.json','job.json'))
        for name,n,cols in zip(NAMES[:2],[105,297],[16,48],strict=True):
            def both(k):
                return [z.read(p+'arms/'+name+'/'+k) for p in paths]
            a,b=map(records,both('e38-frames.csv'))
            assert len(a)==len(b)==n
            assert set(r['view'] for r in a)=={'0','1','2'} and set(r['shadow'] for r in a)=={'Hard','None'}
            assert all(set(r['order'].split(';'))==set('1234567') for r in a+b)
            for frame in a+b:
                assert len(frame['raw'])==64 and len(frame['actual'].split(';'))==7*16
            same={k:sum(x[k]==y[k] for x,y in zip(a,b,strict=True)) for k in a[0]}
            assert all(same[k]==n for k in ('query','phase','axis','step','shadow','view','camera','rig'))
            j1,j2=[buf.splitlines() for buf in both('e37-columns.txt')]
            assert len(j1)==len(j2)==cols
            j=sum(u==v for u,v in zip(j1,j2,strict=True))
            m1,m2=both('e37-model.txt')
            gt=[v for buf in both('e32-target-repeat.csv') for v in records(buf)]
            assert len(gt)==6
            max_raw=max(float(x['first_raw'])**.5 for x in gt)
            logs=[v for buf in both('e37-gt-log.csv') for v in records(buf)]
            max_log=max(float(v['frozen_F']) for v in logs)
            success=all(x==n for x in same.values()) and j==cols and m1==m2 and max_raw<=1e-5 and max_log<=1e-10
            if stage=='cold':
                assert same['actual']==same['atlas']==n
            elif stage=='cold-canonical':
                assert same['order']==n
                for left,right in zip(a,b):
                    x,y=[np.fromstring(v['actual'],sep=';').reshape(-1,16) for v in [left,right]]
                    assert np.array_equal(x[:,:15],y[:,:15])
            else:
                assert success
            rows.append(dict(stage=stage,case=name,binary=proc[0]['assemblies']['Assembly-CSharp-Editor.dll'],
                first_order=a[0]['order'],second_order=b[0]['order'],frames=n,order_exact=same['order'],
                atlas_exact=same['atlas'],camera_exact=same['camera'],actual_exact=same['actual'],rgb_exact=same['raw'],
                columns=cols,J_exact=j,model_exact=m1==m2,max_GT_raw=max_raw,max_GT_log_F=max_log,passed=success))
    return rows


def evaluate(z):
    audit=records((D/'spot-transfer.csv').read_bytes())
    assert [x['id'] for x in audit]==list(NAMES[:2])
    assert all(r['exact']=='True' and r['train_equal']=='True' and r['expected_sha256']==r['actual_sha256']
               and int(r['expected_bytes'])==31653888 for r in audit)
    common=['paired-fixed/O0/','paired-fixed/O1/','outer/']
    jobs=[json.loads(z.read(p+'job.json')) for p in common]
    assert all(j['cases']==jobs[0]['cases'] for j in jobs)
    assert jobs[0]['arms']==jobs[1]['arms']
    assert all(json.loads(z.read(p+'process.json'))['return_code']==0 for p in common)
    src=json.loads(z.read('outer/sources.json'))
    assert len(src['source'])==130 and jobs[2]['source_sha256']==src['code']
    assert all(a['policy']=='e33-unlock' and a['e33Unlock']==0 for a in jobs[2]['arms'])
    assert all(a['policy']=='e31-lm' for a in jobs[0]['arms'])
    assert all(a['e28AnchorDirection'] and a['method']=='C3' and a['e31Seconds']==300 and a['e30FitViews']==3
               for j in jobs for a in j['arms'])
    cases={c['id']:c for c in jobs[0]['cases']}
    assert set(cases)==set(NAMES)
    assert all(cases[r['id']]['frames_sha256']==r['actual_sha256'] for r in audit)
    arms=[]; lamps=[]; pairs=[]
    for name in NAMES:
        case=cases[name]
        dirs=[p+'arms/'+name+'/' for p in common]
        def read(k):
            return [z.read(d+k) for d in dirs]
        scenes=[json.loads(x) for x in read('scene.json')]
        trials=[json.loads(x) for x in read('result.json')]
        cam=read('observation-cameras.csv')
        logs=[records(buf) for buf in read('branch-trace.csv')]
        retakes=[records(buf) for buf in read('e32-target-repeat.csv')]
        configs=('unity','urp','graphics','renderer','colorSpace','boundsMin','boundsMax','scene','lamps','width','height','gpu')
        for i,run in enumerate(('O0','O1','E36-U0')):
            result=trials[i]
            assert result['status']=='completed' and result['targetSha256']==case['target_sha256']
            assert result['sourceSha256']==jobs[i]['source_sha256']
            assert all(np.allclose(result[k],case[k],atol=4e-16,rtol=0) for k in ('initial','truth'))
            assert result['e31BudgetSeconds']==300 and 0<result['optimizationSeconds']<=300
            assert [r['view'] for r in retakes[i]]==['0','1','2']
            assert all(r['first_hash']==r['second_hash'] for r in retakes[i])
            raw=max(float(r['first_raw'])**.5 for r in retakes[i])
            scores=physical(case,scenes[i],result['final'])
            lamps.extend(dict(case=name,run=run,**r) for r in scores)
            passed=sum(int(r['passed']) for r in scores)
            arms.append(dict(case=name,run=run,policy=result['policy'],training_sha=result['targetSha256'],
                   full_target_sha=case['frames_sha256'],GT_max_relative_l2=raw,GT_pass=raw<=1e-5,
                   cameras_same=cam[i]==cam[0],config_same=all(scenes[0][k]==scenes[i][k] for k in configs),
                   initial_F=result['initialLoss'],final_F=result['loss'],held_raw=result['heldRaw'],
                   held_log=result['heldLog'],held_display=result['heldDisplay'],eligible=len(scores),matched=passed,
                   recovery=passed==len(scores),stop=result['stop'],models=result['models'],accepted=result['accepted'],
                   cameras=result['cameras'],seconds=result['optimizationSeconds'],final_equal_O0=result['final']==trials[0]['final']))
        def same(file):
            return z.read(dirs[0]+file)==z.read(dirs[1]+file)
        cols=[z.read(d+'e37-columns.txt').splitlines() for d in dirs[:2]]
        assert len(cols[0])==len(cols[1]) and len(cols[0]) in (16,48)
        common_gt=[records(z.read(d+'e37-gt-log.csv')) for d in dirs[:2]]
        gt_pass=all(row['GT_pass'] for row in arms[-3:-1]) and all(max(float(x['frozen_F']),float(x['repeat_F']))<=1e-10 for arr in common_gt for x in arr)
        criteria=dict(gt_ok=gt_pass,camera_equal=cam[0]==cam[1],config_equal=arms[-2]['config_same'],
                    center_equal=same('e37-center.txt'),model_equal=same('e37-model.txt'),columns_equal=cols[0]==cols[1],
                    trajectory_equal=logs[0]==logs[1],counts_equal=all(trials[0][k]==trials[1][k] for k in ('models','accepted','stop','cameras')),
                    final_equal=arms[-2]['final_equal_O0'])
        pairs.append(dict(case=name,exact_columns=sum(a==b for a,b in zip(*cols,strict=True)),columns=len(cols[0]),
                          **criteria,passed=all(criteria.values())))
    return arms,lamps,pairs


def main(build):
    if build:
        export()
    with zipfile.ZipFile(D/'spot-receipts.zip') as z:
        assert not any(n.lower().endswith(('.rgb','.exr','.png','.zip')) for n in z.namelist())
        c=cold(z)
        a,l,p=evaluate(z)
    emit('spot-cold.csv',c,build)
    emit('spot-runs.csv',a,build)
    emit('spot-lamps.csv',l,build)
    emit('spot-pairs.csv',p,build)
    print('Cold comparison before and after calibration:',[sum(r['rgb_exact'] for r in c if r['stage']==s) for s in COLD])
    print('Common host',sum(r['passed'] for r in p),'of',len(p),'exact pairs')
    for name in NAMES:
        print(name,[(r['run'],r['matched'],r['eligible'],r['GT_pass']) for r in a if r['case']==name])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    main(parser.parse_args().build)
