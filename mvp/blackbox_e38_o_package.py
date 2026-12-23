"""Publish compact receipts. Do not include the sealed X/M proposals or assets."""
import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from blackbox_e38_o_evaluate import (R, B, E, DOC, ROOT, pre, observations, truth_catalog, sha, rows,
    load, csv_out, display, read_frame, collect, cost_matches, make_plan, GROUPS, pose_hash)
from blackbox_e38_o_native import W, X, sources


def safe(name,content):
    assert not name.startswith('/') and '..' not in name.split('/')
    if name.endswith(('.json','.txt','.csv','.jsonl','.py')):
        if re.search(rb'[A-Za-z]:[\\/]|[\\/]Users[\\/]|-----BEGIN .*PRIVATE KEY',content):
            raise ValueError('Machine-specific data: '+name)
        assert not any(('/'+x+'/').encode() in content for x in X)


def save(name,entries):
    path=DOC/name
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for key,item in sorted(entries.items()):
            data=item.read_bytes() if isinstance(item,Path) else item
            safe(key,data)
            info=zipfile.ZipInfo(key,date_time=(2026,12,22,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    print(name,len(entries),path.stat().st_size)


def add(folder,prefix,entries,check=lambda p:True):
    for p in folder.rglob('*'):
        if not p.is_file() or not check(p):
            continue
        rel=p.relative_to(folder).as_posix()
        if (p.suffix in ('.json','.csv','.txt','.jsonl') or p.name=='complete') and p.name!='error.txt':
            entries[prefix+rel]=p


def packs():
    data={}
    for label,folder in [('blind/',B),('R/',R)]:
        for p in folder.glob('*.json'):
            if not p.name.startswith('binary-') and p.name!='protocol.json':
                data[label+p.name]=p
        for p in (folder/'targets').glob('*.rgb'):
            data[label+'targets/'+p.name]=p
    save('training-inputs.zip',data)
    data={}
    for path,prefix in [(B,'blind/'),(R,'R/'),(pre.WORK/'p0r-aligned-first-model','R-prefix/')]:
        add(path,prefix,data,lambda p:p.parent!=path or p.name.startswith('binary-') or p.suffix=='.csv')
    data['native/source-lock-v3.json']=W/'source-lock-v3.json'
    data['native/native-v3.py']=W/'native-v3.py'
    locked=load(W/'source-lock-v3.json')
    assert locked['sources']=={k:sha(v) for k,v in sources().items()}
    data['native/this-run.json']=json.dumps(dict(candidate=pre.CANDIDATE,sources=locked['sources'],
        runner=sha((ROOT/'mvp/blackbox_e38_o_native.py').read_bytes().replace(b'\r\n',b'\n'))),indent=2).encode()
    save('solver-receipts.zip',data)
    data={}
    def include(p):
        rel=p.relative_to(E).parts
        return (rel[0] not in {'sealed','preregister','preregister.json','preregister-v2.json',
                   'C-training','C-training.json'} and not any(x in rel for x in X))
    add(E,'',data,include)
    add(pre.WORK/'preflight-evaluator','GT-audit/',data)
    truths=truth_catalog()
    reference=observations()
    data['truth.json']=json.dumps({k:truths[k] for k in reference},sort_keys=True).encode()
    for case,frames in reference.items():
        data[f'held/{case}.rgb']=frames[1:].astype('<f4').tobytes()
    for scene in ('room','complex'):
        data[f'C-training-legal/{scene}/pixels.rgb']=E/'C-training-legal'/scene/'pixels.rgb'
    for key in data:
        assert not any(x in key for x in X)
    save('independent-evaluator.zip',data)
    files=[]
    for folder in (B/'B-model-C3',B/'B-model-H1'):
        for frame in sorted(folder.glob('*/*')):
            if frame.suffix in ('.f32','.rgb'):
                files.append(dict(file=frame.relative_to(W).as_posix(),size=frame.stat().st_size,sha256=sha(frame.read_bytes())))
    csv_out('local-arrays.csv',files)


def example_frames():
    from PIL import Image, ImageDraw, ImageFont
    trials=rows((DOC/'paired-trials.csv').read_bytes())
    arms=[r for r in trials if r['group']=='A-O0']
    passed=next(r for r in arms if r['gained']=='1')
    failed=max((r for r in arms if r['id'].endswith('N3') and float(r['initial_F'])>float(r['final_F'])),
               key=lambda r:float(r['initial_F'])/float(r['final_F']))
    worst=max((r for r in trials if r.get('edit_nrmse')),key=lambda r:float(r['edit_nrmse']))
    manifest=load(E/'independent-index.json')
    reference=observations()
    rendered={}
    for group,job in [(g,j) for g in ('independent','dim-half') if (E/(g+'.json')).exists() for j in load(E/(g+'.json'))['tasks']]:
        folder=E/group/job['id']
        for j,x in enumerate(job['rig_options']):
            rendered[pose_hash(x['lamps'])]=folder/f'{j}-0.rgb'
    def image_of(x,scale=1.):
        data=np.clip(np.rint(255*display(x.reshape(256,448,3)*scale)),0,255).astype('u1')
        return Image.fromarray(data[::-1])
    examples=[]
    editrows=rows((DOC/'edit-response.csv').read_bytes())
    for idx,(label,arm) in enumerate([('recovered',passed),('train-down',failed),('worst-edit',worst)]):
        target=reference[arm['case']]
        info=[m for m in manifest if (m['group'],m['id'])==(arm['group'],arm['id'])]
        initial,final=[read_frame(rendered[m['pose']]) for m in info]
        entries={'target.rgb':target.astype('<f4').tobytes(),'initial.rgb':initial.astype('<f4').tobytes(),
                 'final.rgb':final.astype('<f4').tobytes()}
        names=['Reference','Initial','Returned']
        lines=[('V'+str(view),[a[i] for a in (target,initial,final)]) for i,view in enumerate((0,3,4))]
        example=dict(label=label,group=arm['group'],id=arm['id'],initial_F=arm['initial_F'],final_F=arm['final_F'],
                     final_joint=arm['final_joint'],edit_nrmse=arm['edit_nrmse'])
        if idx==2:
            select=[r for r in editrows if (r['group'],r['id'])==(arm['group'],arm['id'])]
            item=max(select,key=lambda r:float(r['error_sq']))
            j=int(item['gt_lamp'])-1
            ((b0,a0),(b1,a1))=info[1]['edits'][j]
            edited=[read_frame(rendered[t]) for t in (b0,a0,b1,a1)]
            for t,img in zip(('reference-before','reference-after','return-before','return-after'),edited):
                entries[t+'.rgb']=img.astype('<f4').tobytes()
            dg,dp=edited[0]-edited[1],edited[2]-edited[3]
            names=['Reference dimming','Returned dimming','Absolute error']
            lines=[('V'+str(v),[dg[i],dp[i],abs(dg[i]-dp[i])]) for i,v in [(1,3),(2,4)]]
            example['lamp_by_max_squared_error']=j+1
        sheet=Image.new('RGB',(1400,64+268*len(lines)),(18,23,33))
        draw=ImageDraw.Draw(sheet)
        font=ImageFont.truetype('segoeui.ttf',17) if Path('C:/Windows/Fonts/segoeui.ttf').exists() else ImageFont.load_default()
        draw.text((44,8),f"E38-O   {arm['group']}   {arm['id']}   {label}"+
                  (f"   lamp {j+1}   50% dimming   before minus after" if idx==2 else ''),fill='#f3f5ff',font=font)
        for col,n in enumerate(names):
            draw.text((44+452*col,36),n,fill='#cad6e8',font=font)
        for i,(title,values) in enumerate(lines):
            draw.text((10,180+268*i),title,fill='#cad6e8',font=font)
            for j,x in enumerate(values):
                sheet.paste(image_of(x),(40+452*j,60+268*i))
        sheet.save(DOC/(label+'.png'))
        save('keyframes/'+label+'.zip',entries)
        examples.append(example)
    csv_out('examples.csv',examples)


def digests():
    files=[]
    for p in sorted((ROOT/'mvp').glob('*e38*.py'))+sorted((ROOT/'mvp').glob('E38*.cs')):
        files.append(dict(path=p.relative_to(ROOT).as_posix(),sha256_lf=sha(p.read_bytes().replace(b'\r\n',b'\n'))))
    csv_out('source-index.csv',files)
    lines=[]
    for p in sorted(DOC.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS.txt':
            lines.append(sha(p.read_bytes())+'  '+p.relative_to(DOC).as_posix())
    (DOC/'SHA256SUMS.txt').write_bytes(('\n'.join(lines)+'\n').encode())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['packs','frames','index','all'])
    a=ap.parse_args().action
    if a in ('all','packs'):
        packs()
    if a in ('all','frames'):
        example_frames()
    if a in ('all','index'):
        digests()
