"""Native regression for sharing the Point editor with AL. No optimization or training."""
import csv
import io
import json
import numpy as np

from blackbox_e38_o_capture import (AL,AP,OUT,assets,launch,task,lighting,read,sha,geometry,compose,design)
from blackbox_e38_o_batch import checked_launch


def check():
    frozen={r['name']:r for r in csv.DictReader((OUT/'capture-audit.csv').open(encoding='utf-8'))}
    assert set(frozen)==set(AL)
    original=assets()
    mesh=launch('shared-mesh',[task(name,'mesh') for name in AL])
    reference=checked_launch('shared-reference',[task(name,'deployment',draws=lighting(design(name))) for name in AL])
    rows=[]
    for name in AL:
        data=read(mesh/name/'meta.json')
        fields=geometry(name,verify_mesh=mesh)
        image,_=compose(reference/name,fields,design(name))
        with io.BytesIO() as f:
            np.save(f,image.astype('<f4'))
            h=sha(f.getvalue())
        row=dict(name=name,camera_sha=sha(json.dumps([data['world'],data['projection']],sort_keys=True).encode()),
                 geometry_sha=sha((mesh/name/'triangles.f32').read_bytes()),gt_display_sha=h)
        row['exact']=all(v==frozen[name][k] for k,v in row.items())
        rows.append(row)
        print(name,row['exact'],flush=True)
    assert assets()==original and not (AP/'Assets/LightingMvp/Editor/E38AutoLight.cs').exists()
    with (OUT/'shared-host.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    assert all(r['exact'] for r in rows)


if __name__=='__main__':
    check()
