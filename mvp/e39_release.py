"""Assemble the E39 run inventory and compact native receipts for the forward and LM tests."""
import hashlib
import json

import numpy as np

from e39_replay import A,D,W,SOURCE,rows,out,sha,read


def digest_stream(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def receipts():
    from e39_evidence import add,save_zip
    files={}
    for name in ['F/main','F/forward','P1']:
        root=W/name
        add(root,files,W,{'scene.json','calibration.txt','charge.csv','meta.json','atlas.txt',
                          'first-center.csv','first-columns.csv','first-model.csv','slot-calibration.txt','draws.csv','result.json',
                          'scores.csv','trust-trials.csv','failure.txt'})
        for f in root.glob('*.json'):
            files[f.relative_to(W).as_posix()]=f
    binary=[]
    for name in ['F','P1']:
        for f in sorted((W/name).rglob('*')):
            if f.suffix in ('.rgb','.f32','.npz') and f.is_file():
                binary.append(dict(file=f.relative_to(W).as_posix(),bytes=f.stat().st_size,sha256=digest_stream(f)))
            if f.name=='surface.npz':
                with np.load(f) as data:
                    loc=f.relative_to(W).parent.as_posix()
                    files[loc+'/samples.i32']=data['ids'].astype('<i4').tobytes()
                    files[loc+'/depth.json']=json.dumps(dict(seconds=float(data['seconds']) if 'seconds' in data else None,faces=6*len(data['ids']))).encode()
    out('probe-hashes.csv',binary)
    save_zip('probes.zip',files)


def lm_summary():
    trials=rows(D/'lm-step.csv')
    totals=[]
    for method in ('C3','H1','proxy'):
        for material in ('A','C','AC'):
            sub=[r for r in trials if r['method']==method and r['material'] in material]
            cases=sorted({r['case'] for r in sub})
            def overhead(t):
                a=[r for r in sub if r['case']==t]
                assert len(a)==3
                return (sum(float(a[0][k]) for k in ('setup_s','geometry_s','control_s','lm_s'))+
                        sum(float(r['test_s']) for r in a))
            gains=[float(r['gain'])/float(r['F_before']) for r in sub if r['legal']=='True']
            totals.append(dict(method=method,material=material,cases=len(cases),attempts=len(sub),legal=len(gains),
               accepted=sum(r['accepted']=='True' for r in sub),
               cases_any_accept=sum(any(r['case']==k and r['accepted']=='True' for r in sub) for k in cases),
               median_relative_gain=np.median(gains),median_full_charge_s=np.median([overhead(k) for k in cases]),
               median_setup_cameras=np.median([int(r['setup_cameras']) for r in sub]),
               median_test_cameras=np.median([float(r['test_cameras']) for r in sub])))
    return totals


def assemble():
    manifest=[]
    spec=sha((D/'protocol.json').read_bytes())
    def line(phase,ident,source,target,report,status='complete',blocked='',stop='',**more):
        manifest.append(dict(phase=phase,id=ident,base_commit=SOURCE,protocol_sha=spec,input=source,
                          target_or_raw_sha=target,status=status,blocked=blocked,stop=stop,report=report,**more))
    for r in rows(D/'replay/matching.csv'):
        line('P0-R',r['id'],'x-evaluator.zip/sealed-90.json',r['old_sha'],'replay/matching.csv',
             stop='replay_only',receipt='replay/native.zip')
    cost={r['id']:r for r in rows(D/'cost.csv')}
    for r in rows(D/'paired-48.csv'):
        c=cost[r['id']]
        assert r['legal']=='True'
        line('P0-V',r['id'],'solver.zip/starts/'+r['key']+'.json',r['target'],'paired-48.csv',
             stop=c['stop'],receipt='solver.zip + evaluation.zip',start_sha=r['start'],
             train_s=c['seconds'],train_cameras=c['native_cameras'],depth_faces=c['faces'])
    for row in rows(D/'main-light.csv'):
        name='-'.join(row[k] for k in ('view','axis','degrees','multiplier','hard'))
        line('P0-F',name,'F/main/usage-256.json',row['raw_sha'],'main-light.csv',receipt='probes.zip')
    raw={r['file']:r['sha256'] for r in rows(D/'probe-hashes.csv')}
    for path,digest in raw.items():
        if path.startswith('F/forward/basis/') and path.endswith('/basis.f32'):
            line('P0-F',path.split('/')[-2],'F/forward/basis.json',digest,'material-forward.csv',receipt='probes.zip')
    lm=rows(D/'lm-step.csv') if (D/'lm-step.csv').is_file() else []
    for r in lm:
        ok=r['legal']=='True'
        line('P1',r['id'],'P1/plans.json',raw.get('P1/returns/'+r['id']+'/full.rgb',''),
             'lm-step.csv',status='complete' if ok else 'rejected',blocked='' if ok else 'infeasible',
             stop='fixed_step',receipt='probes.zip')
    assert len(lm) in (0,72)
    assert len(manifest)==72+48+24+56+len(lm) and len({r['id'] for r in manifest})==len(manifest)
    out('manifest.csv',manifest)
    if lm: out('lm-summary.csv',lm_summary())


if __name__=='__main__':
    receipts()
    assemble()
