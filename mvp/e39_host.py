"""Three native project scenes. Extend the common editor without modifying a scene file."""
import sys, time, shutil
import numpy as np
from e39_replay import ROOT,D,W,A,read,sha,extra,rows,out
from blackbox_e38_o_x_host import P,EXP,staged,overlay as old,launch,UNITY,vec,write_frozen
from blackbox_e38_o_workspace import MASTER,shared

B=W/'V'
E=B/'evaluator'
O=B/'online'
T=(0,5,6)
H=(3,4)
S=('inside','museum','alchemist')
PROFILES={
'inside':('E34InsideStage/Scn_InsideMood.unity',(-4.8,.20,4.2),(4.8,3.,11.8),
          [(-.6,4.68,-13),(4.2,2.6,4.35),(-4.5,2.3,11.5),(-3.8,2.5,4.4),(3.8,2.75,11.25)],
          [(0,1.,8),(0,1.,8.7),(0,1.,7.15),(1.,.95,8.5),(-1.,1.,7.25)]),
'museum':('E35Scenes/e35-museum/Scenes/MuseumScene.unity',(3.82,1.,-.2),(10.4,5.4,8.45),
          [(8.65,2.2,-1.4),(10.7,2.7,6.85),(4.15,2.65,7.8),(4.8,2.3,.7),(9.55,2.9,4.65)],
          [(6.2,1.65,5.35),(6.15,1.55,3),(7.2,1.5,2.9),(7.35,1.7,5),(5.65,1.95,3)]),
'alchemist':('E35Scenes/e35-alchemist/BK_AlchemistHouse/Scenes/Scene.unity',(1.4,1.04,1.6),(8.3,2.96,5.95),
          [(7.9,1.7,2.1),(2.1,1.85,5.6),(5.35,2.54,5.9),(2.5,2.3,2.25),(7.05,2.48,5.15)],
          [(4.7,1.4,4.8),(5.45,1.45,3.75),(6.35,1.49,2.3),(5.,1.35,4.2),(4.4,1.44,2.8)])}


def install():
    shared()
    # Use one import cache for all captures. Source and imported assets have independent metadata.
    for name in ['E34InsideStage','E35Scenes']:
        for suffix in ['','.meta']:
            p=MASTER/'Assets'/(name+suffix)
            q=P/'Assets'/p.name
            if not q.exists() and p.exists():
                (shutil.copytree if p.is_dir() else shutil.copy2)(p,q)
    hashes={}
    for folder in ('E34InsideStage','E35Scenes'):
        for p in (MASTER/'Assets'/folder).rglob('*'):
            if p.is_file():
                rel=p.relative_to(MASTER).as_posix()
                hashes[rel]=sha(p.read_bytes())
                assert sha((P/rel).read_bytes())==hashes[rel]
    write_frozen(B/'import.json',hashes)
    print('Shared import',len(hashes),flush=True)


def cfg(s,name,material='A',views=(0,),**kw):
    asset,lo,hi,eyes,looks=PROFILES[s]
    ext=dict(asset_path='Assets/'+asset,min=vec(lo),max=vec(hi),ambient=.035,fov=58.,
             train_eye=vec(eyes[0]),train_look=vec(looks[0]),
             hold_eyes=list(map(vec,eyes[1:3])),hold_looks=list(map(vec,looks[1:3])))
    key='inside-stage' if s=='inside' else 'e35-'+s
    h=read(B/'import.json')[ext['asset_path']]
    return dict(id=name,k=7,views=list(views),scene=key,scene_hash=h,x_material=material,external_scene=ext,
                e36_eyes=list(map(vec,eyes[3:])),e36_looks=list(map(vec,looks[3:])),**kw)


def jobs(root,tag,role,tasks):
    root.mkdir(exist_ok=True,parents=True)
    return launch(UNITY,P,root,tag,tasks,4,role)


if __name__=='__main__' and sys.argv[1]=='install':
    install()

def overlay():
    src=old()
    code=extra(src[EXP].decode())
    def change(a,b):
        nonlocal code
        assert code.count(a)==1,a
        code=code.replace(a,b)
    change('case "x-geometry":','case "audit39": E39Audit(scene,task,dir); break;\n                                case "physics39": E39Physics(scene,dir); break;\n                                case "x-geometry":')
    change('private static void XBasis(', (ROOT/'mvp/E39Native.cs').read_text()+'\n            private static void XBasis(')
    change('int adapted = XMaterials(task.x_material,transientMaterials);',
        'int adapted = E35PrepareMaterials(transientMaterials) + XMaterials(task.x_material,transientMaterials);')
    for k,op in [('eye','position'),('look','position + camera.transform.forward')]:
        a='new[] { camera.transform.'+op+' }.Concat(external.hold_'+k+'s)'
        change(a,'Enumerable.Repeat(camera.transform.'+op+',3).Concat(external.hold_'+k+'s)')
    change('if (!(collider is BoxCollider c)) throw new InvalidDataException("Non-box Collider type: "+collider);',
           'if (!(collider is BoxCollider c)) continue; // Live Physics.CheckSphere includes every collider type.')
    change('scene.Capture(Array.Empty<Lamp>(),LightShadows.Hard);\n                if (fixedK) {',
           'if(task.method!="risk") scene.Capture(Array.Empty<Lamp>(),LightShadows.Hard);\n                if (fixedK && task.method!="risk") {')
    change('new Vector3(point.x,y,point.z)','new Vector3(point.x,point.y+y,point.z)')
    change('var original=rend.sharedMaterial;', 'var slots=rend.sharedMaterials; for(int slot=0;slot<slots.Length;slot++) { var original=slots[slot];')
    change('rend.sharedMaterial=m;', 'slots[slot]=m;')
    change('++changed;', '++changed; } rend.sharedMaterials=slots;')
    change('if(original.shader.name!="Universal Render Pipeline/Lit" || original.GetFloat("_Surface")!=0)\n                        throw new InvalidDataException("Unsupported receiver " + original.shader.name);',
           'if(!original || original.shader.name!="Universal Render Pipeline/Lit" || original.GetFloat("_Surface")!=0) continue;')
    change('foreach (var light in authored) Object.DestroyImmediate(light);',
           'foreach(var l in authored) l.enabled=false; if (Object.FindObjectsOfType<Light>(true).Any(l=>l.isActiveAndEnabled)) throw new InvalidDataException("E39 authored light remained active");')
    change('scene.Apply(Array.Empty<Lamp>(),LightShadows.None);\n                Capture();',
           'scene.Apply(Array.Empty<Lamp>(),LightShadows.None); scene.Backend.CaptureRgb(0,frame); scene.Backend.CaptureRgb(0,frame);\n                Capture();')
    src[EXP]=code.encode()
    return src


def audit(tag='inspect'):
    tasks=[]
    for s in S:
        _,lo,hi,*_=PROFILES[s]
        q=np.random.default_rng([39,S.index(s),11]).uniform(lo,hi,(4096,3)).astype('<f4')
        tasks.append(cfg(s,s,views=[0,3,4,5,6],x_pos=list(map(vec,q))))
    with staged(P,overlay()):
        jobs(B,tag,'audit39',tasks)


if __name__=='__main__' and sys.argv[1]=='audit':
    audit(sys.argv[2] if len(sys.argv)>2 else 'inspect')

def geometry():
    import blackbox_e38_o_capture as c
    tasks=[cfg(s,f'{s}-{v}',views=[v]) for s in S for v in T+H]
    with staged(P,overlay()):
        root=jobs(B,'geometry','x-geometry',tasks)
    c.A=B
    c.POSES=dict.fromkeys(S)
    for t in tasks:
        name=t['id']
        dest=root/name/'surface.npz'
        if dest.exists() or name[-1] in '34': continue
        start=time.perf_counter()
        data=c.geometry(name)
        np.savez(dest,**data,seconds=time.perf_counter()-start)
        print(name,data['triangles'],data['area'],flush=True)


if __name__=='__main__' and sys.argv[1]=='geometry':
    geometry()
