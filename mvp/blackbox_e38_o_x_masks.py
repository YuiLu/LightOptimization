"""Pre-outcome geometry checks for registration-free material, neutral and insertion diagnostics."""
import json
from pathlib import Path
import numpy as np
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from scipy.ndimage import maximum_filter,minimum_filter
from blackbox_e38_o_capture import A,read,WIDTH,HEIGHT,unproject,write_frozen,sha
from blackbox_e38_o_x_host import BASE


def cast(path):
    meta=read(path/'meta.json')
    sc=EmbreeScene()
    tri=np.fromfile(path/'triangles.f32','<f4').reshape(-1,3,3)
    mesh=TriangleMesh(sc,tri)
    world=np.array(meta['world']).reshape(4,4).T
    world[:3,2]*=-1
    proj=np.array(meta['projection']).reshape(4,4).T
    k=np.array([[proj[0,0]*WIDTH/2,0,WIDTH/2],[0,proj[1,1]*HEIGHT/2,HEIGHT/2],[0,0,1]])
    eye=world[:3,3]
    rays=unproject(np.ones((HEIGHT,WIDTH)),k,world).reshape(-1,3)-eye
    def hits(o,d):
        return sc.run(np.ascontiguousarray(o,'f4'),np.ascontiguousarray(d,'f4'),output=1)
    out=hits(eye+meta['near']*rays,rays)
    pts=eye+(out['tfar']+meta['near'])[:,None]*rays
    return pts,out['primID'],tri,eye,rays


def locate(s):
    scenes=[cast(A/'geometry'/f'{s}-{v}') for v in (3,4)]
    tri=scenes[0][2]
    lo=tri.min(1)
    hi=tri.max(1)
    grid=np.arange(-3,3.01,.2)
    candidates=[]
    for xx in grid:
        for zz in grid:
            p=np.round([xx,.20,zz],4)
            d=np.array([.27,.197,.27])
            if np.any(((p+d>=lo)&(p-d<=hi)).all(1)):
                continue
            counts=[]
            for pts,ids,_,eye,rays in scenes:
                floor=(abs(pts[:,1])<.003)&(np.linalg.norm(pts[:,[0,2]]-p[[0,2]],axis=1)<.21)
                center=p-[0,.025,0]
                a=center-eye
                t=(rays@a)/np.square(rays).sum(1)
                dist=np.linalg.norm(rays*t[:,None]-a,axis=1)
                ok=(t>0)&(dist<.14)&(np.linalg.norm(pts-eye,axis=1)>np.linalg.norm(a)-.05)
                counts.extend([int(floor.sum()),int(ok.sum())])
            if min(counts)>10:
                candidates.append(dict(center=p.tolist(),counts=counts))
    candidates.sort(key=lambda v:-min(v['counts']))
    selected=[]
    for item in candidates:
        if not selected or np.linalg.norm(np.subtract(selected[0]['center'],item['center']))>=.85:
            selected.append(item)
        if len(selected)==2:
            break
    assert len(selected)==2,(s,len(candidates))
    return selected


if __name__=='__main__':
    records={s:locate(s) for s in ('room','complex')}
    print(records)
    write_frozen(BASE/'objects.json',records)


def evaluate_masks():
    import csv
    from blackbox_e38_o_x_host import cfg,staged,P,overlay,run_jobs,vec
    from blackbox_e38_o_inputs import csv_out
    tasks=[]
    for s,items in read(BASE/'objects.json').items():
        for v in (0,3,4,5,6):
            name=f'{s}-{v}'
            tasks.append(cfg(s,name,views=[v]))
            if v in (3,4):
                tasks.append(cfg(s,name+'-insert',views=[v],x_objects=[vec(i['center']) for i in items]))
    with staged(P,overlay()):
        root=run_jobs(BASE/'development','masks','x-geometry',tasks)
    stats=[]
    for t in tasks:
        path=root/t['id']
        if not t['id'].endswith('-insert'):
            pts,prim,tri,eye,rays=cast(path)
            with (path/'mesh.csv').open() as f:
                table=list(csv.DictReader(f))
            changed=np.repeat([v['selected']=='1' for v in table],[int(v['count']) for v in table])
            zone=(prim>=0)&changed[prim.clip(min=0)]
            np.savez_compressed(path/'zones.npz',material=zone,xyz=pts)
            stats.append(dict(id=t['id'],mask='changed',pixels=int(zone.sum())))
        else:
            pts,prim,tri,eye,rays=cast(path)
            with (path/'mesh.csv').open() as f:
                table=list(csv.DictReader(f))
            masks={}
            for i,v in enumerate(table):
                if 'XProbe' not in v['path']:
                    continue
                region=(prim>=int(v['first_triangle']))&(prim<int(v['first_triangle'])+int(v['count']))
                assert region.sum()>10
                masks[v['path']]=region
                stats.append(dict(id=t['id'],mask=v['path'],pixels=int(region.sum())))
            assert len(masks)==4
            np.savez_compressed(path/'zones.npz',insert=np.stack(list(masks.values())).any(0),**masks)
    csv_out('autolight/x-masks.csv',stats)
