"""Create small, deterministic allowlisted receipts. No large native caches in version control."""
import zipfile,json,csv,io,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from e39_replay import A,D,W,ROOT,sha,read,rows,out
from e39_metrics import frame,compact,data,similarity
from blackbox_e38_o_evaluate import display
B=W/'V'
O=B/'online'
E=B/'evaluator'
R=W/'R'
F=W/'F'
allowed={'.txt','.csv','.json','.i32','.bits','.jsonl'}


def save_zip(name,entries):
    size=0
    with zipfile.ZipFile(D/name,'w') as z:
        for key,obj in sorted(entries.items()):
            assert Path(key).suffix in allowed and not key.startswith('/') and '..' not in Path(key).parts
            payload=obj.read_bytes() if isinstance(obj,Path) else obj
            if Path(key).suffix not in ('.i32','.bits'):
                assert b':\\' not in payload and b'Users/' not in payload,key
            z.writestr(zipfile.ZipInfo(key),payload,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
            size+=len(payload)
    print(name,len(entries),size,(D/name).stat().st_size)


def add(folder,entries,base,allow):
    for f in folder.rglob('*'):
        if f.name in allow and f.is_file():
            k=f.relative_to(base).as_posix()
            assert k not in entries,k
            entries[k]=f


def ledger(root,patterns):
    total=[]
    for path in patterns:
        for f in sorted(path.glob('*/charge.csv')):
            rec=rows(f)[0]
            total.append(dict(job=f.parent.relative_to(root).as_posix(),**rec))
    return total


def replay():
    files={}
    for folder in ['frames','repeat']:
        add(R/folder,files,R,{'scene.json','charge.csv','calibration.txt','atlas.txt'})
        for k in [folder,'binary-'+folder]: files[k+'.json']=R/(k+'.json')
    save_zip('replay/native.zip',files)
    captures=[]
    for job in ['frames','repeat']:
        for path in sorted((R/job).glob('*')):
            if not path.is_dir(): continue
            meta=read(path/'scene.json')
            for v in ['full','allhalf']+['dim'+str(j) for j in range(1,8)]:
                x=frame(path,v)
                captures.append(dict(run=job,name=path.name,frame=v,sha=sha(x.tobytes()),
                                 E38_view_order_sha=sha(x[:3].tobytes()),count=len(x),range_m=meta['range']))
    out('replay/frames.csv',captures)
    out('replay/cost.csv',ledger(R,[R/'frames',R/'repeat']))


def blind():
    gate=read(D/'risk-freeze.json')
    assert sha((O/'sealed.json').read_bytes())==gate['returns']
    scores={r['id']:r for r in rows(D/'risk-blind.csv')}
    components=[]
    targets=[]
    checkpoints=[]
    for t in read(O/'sealed.json')['results']:
        key,name,n=t['key'],t['id'],t['n']
        ds=O/'warning'/name
        risk=scores[name]
        rgb,response=data(ds)
        assert sha(rgb.tobytes())==risk['full_sha']
        target=frame(O/'targets',key+'-1')[0]
        for j,view in enumerate([0,5,6][:n]):
            m=response[:,j]@response[:,j].T
            components.append(dict(id=name,view=view,gram=compact(m),pixels=448*256,
                   mse_sse=np.square(display(rgb[j].astype(float))-target).sum() if j==0 else None,
                   full_sha=sha(rgb[j].tobytes()),ordered_slots=code_atlas(ds,j)))
        if t['method']=='O7':
            raw=frame(O/'targets',key+'-'+str(n))
            assert sha(raw.tobytes())==t['target_sha']
            targets.append(dict(key=key,views=n,display_sha=t['target_sha'],start_sha=t['start_sha'],
                        sample_indices=','.join(sha(np.load(B/'geometry'/f"{t['scene']}-{v}"/'surface.npz')['ids'].astype('<i4').tobytes()) for v in [0,5,6][:n])))
        for sec in ['60','120','300']:
            ck=t['checkpoints'].get(sec,{})
            checkpoints.append(dict(id=name,cap=sec,available='rig' in ck,stage=ck.get('stage'),seconds=ck.get('seconds'),
               cameras=ck.get('cameras'),rig=json.dumps(ck['rig'],separators=(',',':')) if ck else ''))
    out('risk-components.csv',components)
    out('inputs.csv',targets)
    out('checkpoints.csv',checkpoints)
    files={'sealed.json':O/'sealed.json'}
    add(O/'solve',files,O,{'result.json','scene.json','scores.csv','charge.csv','slot-calibration.txt','first-model.csv',
                         'first-center.csv','draws.csv','calibration.txt','per-camera.txt'})
    add(O/'estimates',files,O,{'solution.json','trace.jsonl'})
    add(O/'warning',files,O,{'atlas.txt','charge.csv','scene.json'})
    add(O/'acquire',files,O,{'charge.csv','scene.json'})
    for p in (O/'starts').glob('*.json'): files['starts/'+p.name]=p
    for p in O.glob('binary-*.json'): files[p.name]=p
    for p in B.glob('oracle-*/*/live/queries.txt'):
        files['physics/'+p.parent.parent.name+'/queries.txt']=p
    for s in ('inside','museum','alchemist'):
        files['pool/'+s+'.csv']=B/'pool'/s/'stream.csv'
        for v in (0,5,6):
            path=B/'geometry'/f'{s}-{v}'
            files['cameras/'+path.name+'/samples.i32']=np.load(path/'surface.npz')['ids'].astype('<i4').tobytes()
            files['cameras/'+path.name+'/meta.json']=path/'meta.json'
    save_zip('solver.zip',files)


def code_atlas(ds,j):
    lines=(ds/'atlas.txt').read_text().splitlines()
    assert len(lines)==8
    sig=[line.split(' ',1)[1].split('/')[j] for line in lines]
    assert len(set(sig))==1,(ds,j)
    order=sig[0].split('|')[0]
    assert sorted(map(int,order.split(';')))==list(range(1,8)),(ds,j,order)
    return order


def evaluation():
    files={'rigs.json':E/'rigs.json','import.json':B/'import.json','lock.json':B/'lock.json'}
    for p in (B/'inspect').glob('*/candidates.csv'): files['draws/'+p.parent.name+'.csv']=p
    for p in B.glob('*.bits'): files['masks/'+p.name]=p
    for variant in ['train']+['score-'+m for m in 'ABCDI']:
        add(E/variant,files,E,{'calibration.txt','scene.json','charge.csv','atlas.txt'})
        files['binary-'+variant+'.json']=E/('binary-'+variant+'.json')
    save_zip('evaluation.zip',files)
    outputs=[]
    for k in ['A','B','C','D','I']:
        for d in sorted((E/('score-'+k)).glob('*')):
            if not d.is_dir(): continue
            for p in sorted(d.glob('*.rgb')):
                outputs.append(dict(material=k,id=d.name,frame=p.stem,sha=sha(p.read_bytes())))
    out('render-hashes.csv',outputs)


def freeze_history():
    evidence={}
    for f in sorted((E/'order-probe').glob('*/visible.txt')):
        original=f.read_text()
        fixed=(E/'train'/f.parent.name/'calibration.txt').read_text()
        evidence[f.parent.name]=dict(rejected=original,production=fixed)
        assert len(set(fixed.split('/')))==1 and sorted(map(int,fixed.split('/')[0].split(';')))==list(range(1,8))
    old=read(D/'protocol.json.rejected') if (D/'protocol.json.rejected').is_file() else read(W/'rejected-protocol.json')
    current=read(D/'protocol.json')
    changes={k for k in old if old[k]!=current[k]}
    assert changes<={'code','overlay','views'}
    assert all(old['views'][k].get('receipt')==current['views'][k].get('receipt') for k in current['views'])
    record=dict(first_lock=read(B/'lock.json.rejected'),final_lock=read(B/'lock.json'),change_fields=sorted(changes),
         unchanged_gt=current['gt_hash'],input_version=current['baseline'],old_code=old['code'],visible=evidence,
         rejection='URP UniversalAdditionalLightData prevented removing Light. Disabled all authored lights and reacquired all dictionaries and targets before solving.')
    (D/'preflight.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())


def costs():
    items=ledger(W,[R/'frames',R/'repeat',B/'inspect',B/'pool',B/'pads',B/'insert-v2',B/'geometry',E/'train',
           O/'acquire',O/'solve',O/'warning']+[E/('score-'+m) for m in 'ABCDI']+[F/'forward'/d for d in ['geometry','basis','native']]
           +[W/'P1'/d for d in ['native','returns']])
    out('native-cost.csv',items)
    wall=[]
    for p in sorted(W.rglob('binary-*.json')):
        if not p.name.endswith('.json') or 'rejected' in p.as_posix(): continue
        r=read(p)
        wall.append(dict(job=p.relative_to(W).as_posix(),wall_s=r['wall_seconds'],log=r['log'],
                         assembly=json.dumps(r['assemblies'],sort_keys=True)))
    out('process-cost.csv',wall)


def index():
    scripts=sorted((ROOT/'mvp').glob('*e39*.py'))+sorted((ROOT/'mvp').glob('E39*.cs'))
    out('source-index.csv',[dict(file=f.relative_to(ROOT).as_posix(),sha256_lf=sha(f.read_bytes().replace(b'\r\n',b'\n'))) for f in scripts])
    checks=[sha(f.read_bytes())+'  '+f.relative_to(D).as_posix() for f in sorted(D.rglob('*')) if f.is_file() and f.name!='hashes.txt']
    (D/'hashes.txt').write_bytes(('\n'.join(checks)+'\n').encode())


if __name__=='__main__':
    for stage in sys.argv[1:]:
        assert stage in ('replay','blind','evaluation','freeze_history','costs','index')
        globals()[stage]()
