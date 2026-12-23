"""Keep labeled, separate replay packages. No Unity project, candidate dictionaries or model weights."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from blackbox_e38_o_package import save
from blackbox_e38_o_x import (BASE,DEV,EVAL,BLIND,SCENES,X,CONDITIONS,OUTPUT,E,read_rgb,
                              geometries,load,sha,rows,csv_out)
from blackbox_e38_o_x_series import lock


def publish():
    lock()
    evaluations=load(EVAL/'sealed-90.json')
    assert len(evaluations)==90
    jobs=load(EVAL/'deploy.json')['tasks']
    train={}; returns={}; judge={}; camera=[]; processes=[]
    for folder,label in [(EVAL,'evaluator'),(DEV,'development'),(BASE,'geometry')]+[
             (BLIND/c,'solver-'+c) for c in CONDITIONS]:
        for file in folder.glob('binary-*.json'):
            item=load(file)
            processes.append(dict(group=label,task=file.stem,wall_seconds=item['wall_seconds'],**item['assemblies']))
    csv_out('autolight/x-processes.csv',processes)
    for scene in SCENES:
        for v in (0,5,6):
            path=BASE/'geometry'/f'{scene}-{v}'
            for file in ('mesh.csv','bounds.csv','meta.json','scene.json','charge.csv'):
                train[f'cameras/{scene}-{v}/'+file]=path/file
            ids=geometries(scene,[v])[0]['ids'].astype('<i4')
            train[f'cameras/{scene}-{v}/samples.i32']=ids.tobytes()
        for mat in 'ABC':
            for j in (1,2):
                folder=DEV/f'dev-render-{j}'/f'{scene}-{mat}'
                for name in ('atlas.txt','charge.csv','scene.json'):
                    returns['development/'+str(j)+'/'+folder.name+'/'+name]=folder/name
    for path in (DEV/'estimates').glob('*/solution.json'):
        returns['development/'+path.parent.name+'/solution.json']=path
    for path in (DEV/'masks').glob('*/zones.npz'):
        with np.load(path) as q:
            for k in q.files:
                if k!='xyz':
                    judge['masks/'+path.parent.name+'/'+k.replace('/','_')+'.bits']=np.packbits(q[k]).tobytes()
    for c in CONDITIONS:
        root=BLIND/c
        for f in (root/'starts').glob('*.json'):
            train[c+'/starts/'+f.name]=f
        for folder in (root/'acquire').iterdir():
            if not folder.is_dir():
                continue
            for k in ('charge.csv','scene.json'):
                train[c+'/capture/'+folder.name+'/'+k]=folder/k
            for k in ('basis.f32','columns.f32'):
                if (folder/k).exists():
                    camera.append(dict(condition=c,scene_view=folder.name,asset=k,bytes=(folder/k).stat().st_size,
                                       sha256=sha((folder/k).read_bytes())))
        for file in (root/'solve').glob('*/*'):
            if file.is_file() and file.suffix in ('.json','.csv','.txt'):
                returns['solver/'+file.parent.name+'/'+file.name]=file
        for file in (root/'estimates').glob('*/*'):
            if file.is_file() and file.suffix in ('.json','.jsonl'):
                returns['solver/'+file.parent.name+'/'+file.name]=file
    csv_out('autolight/x-cache.csv',camera)
    # Drop duplicate targets: the first V0 of a triple and each B or C target are byte-identical.
    for s in SCENES:
        inputs={}
        for name in X:
            if not name.startswith(s+'-'):
                continue
            triple=(BLIND/'AA'/'targets'/(name+'-AA-3.rgb'))
            assert triple.read_bytes()[:448*256*3*4]==(triple.parent/(name+'-AA-1.rgb')).read_bytes()
            inputs[name+'-A-056.rgb']=triple
            for m in 'BC':
                a=BLIND/(m+m)/'targets'/(name+'-'+m+m+'-1.rgb')
                b=BLIND/(m+'A')/'targets'/(name+'-'+m+'A-1.rgb')
                assert a.read_bytes()==b.read_bytes()
                inputs[name+'-'+m+'-0.rgb']=a
        save('autolight/x-targets-'+s+'.zip',inputs)
    judge['checkpoints.json']=EVAL/'checkpoints.json'
    judge['sealed-90.json']=EVAL/'sealed-90.json'
    for name in X:
        judge['reference/'+name+'.json']=E/'preregister-v2'/name/'rig.json'
    for job in jobs:
        folder=EVAL/'deploy'/job['id']
        for k in ('atlas.txt','charge.csv','calibration.txt','scene.json','failure.txt'):
            if (folder/k).exists():
                judge['deploy/'+job['id']+'/'+k]=folder/k
    save('autolight/x-inputs.zip',train)
    save('autolight/x-returns.zip',returns)
    save('autolight/x-evaluator.zip',judge)
    snapshots=[]
    for j in load(EVAL/'checkpoints.json'):
        snapshots.append({k:v for k,v in j.items() if k!='rig'}|dict(
             hash=sha(json.dumps(j['rig'],sort_keys=True).encode()) if 'rig' in j else None))
    csv_out('autolight/x-checkpoints.csv',snapshots)


if __name__=='__main__':
    publish()
