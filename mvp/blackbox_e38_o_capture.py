"""Isolated Unity linear response acquisition and surface sampling for AutoLight."""
import argparse
import io
import math
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from blackbox_e38_o_lock import ROOT, DOC, W, UNITY, AL, K, pre, sha, write_frozen
from e38_autolight_proxy import (Rig, Proxy, Visibility, basis, unproject, eliminate, cube_directions,
                                 fit_basis, trilight, fog, fibonacci, display)

A=W/'autolight'
AP=A/'project'
OUT=DOC/'autolight'
HEIGHT,WIDTH=256,448
LAYERS=((1.35,.52,0.,4.,0.,18.,.6),(.85,.85,1.,3.,.8,24.,.5))
POSES={
 'room': [((2.95,1.55,3.1),(-.15,1.05,0)),((-3.2,1.55,3.25),(.3,1.1,-.7)),
          ((3.2,1.50,-3.2),(-.7,1.1,.5)),((-3.2,1.55,-3.2),(.5,1.1,.7)),((0,1.65,3.35),(0,1.1,-1.6))],
 'complex': [((3.4,1.55,2.95),(-.6,1.05,-.8)),((-3.45,1.55,2.9),(.8,1.05,-.6)),
             ((3.45,1.5,-2.9),(-.7,1.1,.9)),((-3.4,1.5,-2.95),(.7,1.1,.8)),((0,1.65,3.35),(0,1,-1.8)),
             ((-2.85,2.23,-2.61),(.85,1.06,.86))],
 'classroom': [((2.85,1.38,-4.04),(.33,1.32,.91)),None,None,((2.98,1.52,2.54),(-1.1,1.2,-.56)),((-4.59,1.85,2.77),(-3.66,1.36,-1.6))],
 'cornell': [((0,1,-4.1),(0,1,0)),None,None,((-.66,1.2,-3.7),(.05,.92,.2)),((.76,1,-3.55),(-.15,1,.2))]
}
BOUNDS={'complex':((-3.8,1.1,-2.9),(3.8,2.7,2.9)),'room':((-3.25,.95,-3.25),(3.25,2.7,3.25)),
        'classroom':((-5.,1.65,-4.1),(3.2,2.7,2.9)),'cornell':((-.85,1.24,-.86),(.85,1.9,.86))}


def read(p):
    return json.loads(p.read_bytes())


def vec(v):
    return dict(zip('xyz',map(float,v)))


def task(name,mode,**kw):
    scene,i=name.split('-')
    eye,look=POSES[scene][int(i)]
    return dict(id=name,scene=scene,action=mode,eye=vec(eye),look=vec(look),
                fov={'classroom':58,'cornell':42}.get(scene,55),**kw)


def stage():
    source=pre.WORK/'candidate-inputs/Light'
    assets=W/'native-assets/Assets'
    original=ROOT.parent/'LightOptimize/Assets'
    for src,dest in [(assets,AP/'Assets'),(source/'Assets/LightingMvp',AP/'Assets/LightingMvp'),
                     (original/'ClassroomScale',AP/'Assets/ClassroomScale'),
                     (source/'Packages',AP/'Packages'),(source/'ProjectSettings',AP/'ProjectSettings'),
                     (W/'native-assets/Library/PackageCache',AP/'Library/PackageCache')]:
        if not dest.exists():
            shutil.copytree(src,dest)
    editor=ROOT/'mvp/E38AutoLight.cs'
    if (AP/'Temp/UnityLockfile').exists():
        raise RuntimeError('Isolated AL editor busy')
    shutil.copyfile(editor,AP/'Assets/LightingMvp/Editor'/editor.name)
    write_frozen(A/'assets.json',{str(p.relative_to(AP)):sha(p.read_bytes()) for p in (AP/'Assets').rglob('*')
                 if p.is_file() and p.suffix in ('.bytes','.unity','.mat','.jpg','.png')})
    write_frozen(A/'views.json',dict(poses=POSES,k=dict(zip(AL,K)),bounds=BOUNDS,layers=LAYERS))


def launch(tag,tasks):
    job=A/(tag+'.json')
    write_frozen(job,dict(tasks=tasks))
    root=A/tag
    if not all((root/t['id']/'complete').exists() for t in tasks):
        num=len(list(A.glob('unity-'+tag+'-*.log')))
        log=A/f'unity-{tag}-{num}.log'
        print(tag,len(tasks),'native tasks',log,flush=True)
        start=time.perf_counter()
        subprocess.run([str(UNITY),'-batchmode','-force-d3d11','-job-worker-count','4','-projectPath',str(AP),
                        '-executeMethod','LightingMvp.Editor.NativeRecoveryExperiment.BatchE38AutoLight',
                        '-e38Al',str(job),'-logFile',str(log)],check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert all((root/t['id']/'complete').is_file() for t in tasks)
        write_frozen(A/f'{tag}-time.json',dict(wall_s=time.perf_counter()-start,source=sha((ROOT/'mvp/E38AutoLight.cs').read_bytes()),
            binary={p.name:sha(p.read_bytes()) for p in (AP/'Library/ScriptAssemblies').glob('Assembly-CSharp*.dll')}))
    return root


def geometry(name,n=10000,side=32):
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh
    path=A/'geometry'/name
    meta=read(path/'meta.json')
    scene=EmbreeScene()
    triangles=np.fromfile(path/'triangles.f32','<f4').reshape(-1,3,3)
    mesh=TriangleMesh(scene,triangles)
    world=np.array(meta['world']).reshape(4,4).T
    world[:3,2]*=-1
    proj=np.array(meta['projection']).reshape(4,4).T
    k=np.array([[proj[0,0]*WIDTH/2,0,WIDTH/2],[0,proj[1,1]*HEIGHT/2,HEIGHT/2],[0,0,1]])
    eye=world[:3,3]
    rays=unproject(np.ones((HEIGHT,WIDTH)),k,world).reshape(-1,3)-eye
    def cast(o,d):
        return scene.run(np.ascontiguousarray(o,'f4'),np.ascontiguousarray(d,'f4'),output=1)
    result=cast(np.broadcast_to(eye,rays.shape)+meta['near']*rays,rays)
    depth=result['tfar'].astype(float)+meta['near']
    valid=(result['primID']>=0)&(depth<meta['far'])
    depth[~valid]=0
    pts=unproject(depth.reshape(HEIGHT,WIDTH),k,world).reshape(-1,3)
    normal=result['Ng'].astype(float)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
    normal[(normal*rays).sum(1)>0]*=-1
    patch=depth**2/(k[0,0]*k[1,1]*np.maximum(1e-3,np.abs((rays*normal).sum(1))))
    area=patch.sum()
    visible=np.flatnonzero(valid)
    if len(visible)<n:
        raise ValueError(f'{name}: insufficient visible geometry')
    # Limit initial neighborhood graph size using area-weighted presampling, then eliminate in 3D.
    gen=np.random.default_rng([38,12511,list(POSES).index(name.split('-')[0]),int(name.split('-')[1])])
    ids=gen.choice(visible,size=min(n*3,len(visible)),replace=False,p=patch[visible]/area)
    idx=ids[eliminate(pts[ids],n,area)]
    dirs=cube_directions(side)
    cubes=np.empty((n,len(dirs)),dtype=np.float32)
    for begin in range(0,n,64):
        ii=idx[begin:begin+64]
        o=pts[ii]+.003*normal[ii]
        hits=cast(np.repeat(o,len(dirs),axis=0),np.tile(dirs,(len(ii),1)))
        z=hits['tfar']
        z[hits['primID']<0]=np.inf
        cubes[begin:begin+len(ii)]=np.maximum(z.reshape(-1,len(dirs)),1e-5)
    return dict(x=pts,eye=eye,normal=normal,depth=depth,k=k,area=area,ids=idx,
                cubes=cubes.reshape(n,6,side,side),triangles=meta['triangles'])


def light(kind,rgb,position=(0,0,0),direction=(0,0,1),radius=9,angles=(30,60),hard=False):
    return dict(kind=kind,rgb=vec(rgb),position=vec(position),direction=vec(direction),
                range=float(radius),inner=float(angles[0]),outer=float(angles[1]),hard=hard)


def draw(*lights,ambient=None):
    d=dict(lights=list(lights))
    if ambient is not None:
        d.update(dict(zip(('sky','horizon','ground'),map(vec,ambient))))
    return d


def bases(name,geo,n=256):
    w,p,r,d=basis(geo['x'][geo['ids']],n)
    q=1.
    power=d*d
    frames=[draw(),draw(ambient=np.ones((3,3))),draw(ambient=np.eye(3))]
    frames.extend(draw(light('main',[q]*3,direction=-u)) for u in w)
    frames.extend(draw(light('point',[power]*3,position=pos,radius=r)) for pos in p)
    extra=fibonacci(13)
    frames.extend(draw(light('main',[q]*3,direction=-u)) for u in extra)
    frames.extend(draw(light('point',[power]*3,position=pos,radius=r)) for pos in geo['x'][geo['ids']].mean(0)+d*extra)
    return task(name,'basis',pixels=geo['ids'].tolist(),draws=frames)


def create_proxy(name,device='cpu',n=256,dtype=torch.float32):
    geo=np.load(A/'geometry'/name/'surface.npz')
    x=geo['x'][geo['ids']]
    w,p,r,d=basis(x,n)
    tensor=lambda v:torch.as_tensor(v,device=device,dtype=dtype)
    rgb=tensor(np.fromfile(A/f'usage-{n}'/name/'radiance.f32','<f4').reshape(-1,len(x),3))
    if len(rgb)!=2*n+29:
        raise ValueError('Basis count mismatch')
    emit,white,primary=rgb[:3]
    main,local=fit_basis(tensor(x),tensor(w),tensor(p),r,emit,rgb[3:3+n].transpose(0,1),
                         rgb[3+n:3+2*n].transpose(0,1),1.,d*d,urp=True)
    obj=Proxy(tensor(x),emit,trilight(white,primary,emit),main,local,
              fog(tensor(x),tensor(geo['eye']),LAYERS),Visibility(tensor(geo['cubes'])),float(geo['area']))
    return obj,geo,rgb


def design(name):
    scene=name.split('-')[0]
    gen=np.random.default_rng([38,12511,AL.index(name)])
    count=K[AL.index(name)]
    lo,hi=np.array(BOUNDS[scene],float)
    g=gen.uniform(.015,.085,(8,3))
    g[3]=gen.uniform(.18,.54,3)
    g[4]=np.array([-.4,.7,.35])/np.linalg.norm([-.4,.7,.35])
    p=gen.uniform(lo,hi,(count,3))
    color=gen.uniform(.2,1,(count,3))*gen.uniform(.8,4,(count,1))
    distance=np.linalg.norm(hi-lo)
    radius=gen.uniform(.26,.62,(count,1))*distance
    smooth=gen.uniform(.001,.008,(count,1))*distance**2
    directions=gen.normal(0,.3,(count,3))
    directions[:,1]-=1
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    angle=gen.uniform(40,105,(count,1))
    return dict(global_rgb=g.tolist(),local=np.column_stack((p,color,radius,smooth,directions,.55*angle,angle)).tolist(),
                spot=(np.arange(count)%3==1).tolist())


def lighting(r):
    g=np.asarray(r['global_rgb'])
    return [draw(),draw(light('main',g[3],direction=-g[4],hard=True),ambient=g[:3])]+[
        draw(light('spot' if spot else 'point',row[3:6],row[:3],row[8:11],row[6],row[11:]))
        for row,spot in zip(r['local'],r['spot'],strict=True)]


def compose(path,geo,r):
    """Native per-light Unity RGB, undo only the URP inverse-square term; apply Eq.13 and Eq.17–18."""
    x=geo['x']
    raw=np.fromfile(path/'radiance.f32','<f4').reshape(-1,len(x),3).astype(float)
    assert len(raw)==2+len(r['local'])
    g=np.asarray(r['global_rgb'])
    local=raw[2:]-raw[0]
    for i,row in enumerate(r['local']):
        d2=((x-np.asarray(row[:3]))**2).sum(1)
        k=row[7]
        local[i]*=(np.maximum(d2,6.103515625e-5)*k/(d2+k))[:,None]
    tau,weights,v,gamma=fog(torch.from_numpy(x),torch.from_numpy(geo['eye']),LAYERS)
    air=weights.numpy()@g[5:]*(1+gamma*(v.numpy()@g[4])**2)[:,None]
    all_rgb=tau.numpy()*(raw[1]+local.sum(0))+air
    all_rgb[geo['depth']==0]=raw[0,geo['depth']==0]
    return display(torch.from_numpy(all_rgb)).numpy(),local.transpose(1,0,2)*tau.numpy()[:,None,:]


def acquire(names,n=256):
    stage()
    for name in AL:
        write_frozen(A/'evaluation'/f'{name}.json',design(name))
    launch('geometry',[task(k,'mesh') for k in AL+[s+'-'+str(i) for s in POSES for i in (3,4)]])
    tasks=[]
    for name in names:
        path=A/'geometry'/name/'surface.npz'
        if not path.exists():
            start=time.perf_counter()
            data=geometry(name)
            np.savez(path,**data,seconds=time.perf_counter()-start)
        with np.load(path) as geo:
            tasks.append(bases(name,geo,n))
    # Individual view namespaces allow the development view to be reused exactly.
    for t in tasks:
        name=t['id']
        folder=launch(f'basis-{n}-{name}',[t])
        dest=A/f'usage-{n}'/name
        if not dest.exists():
            shutil.copytree(folder/name,dest)
    main=[k for k in names if k in AL]
    for name in main:
        gt=read(A/'evaluation'/f'{name}.json')
        path=launch('gt-'+name,[task(name,'deployment',draws=lighting(gt))])/name
        with np.load(A/'geometry'/name/'surface.npz') as geo:
            image,_=compose(path,geo,gt)
        dest=A/'targets'/name
        dest.mkdir(parents=True,exist_ok=True)
        np.save(dest/'display.npy',image.astype('f4'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['stage','dev','all','held'])
    p.add_argument('--basis',type=int,default=256)
    a=p.parse_args()
    if a.action=='stage':
        stage()
    else:
        names=AL[:1] if a.action=='dev' else AL if a.action=='all' else [s+'-'+str(i) for s in POSES for i in (3,4)]
        acquire(names,a.basis)
