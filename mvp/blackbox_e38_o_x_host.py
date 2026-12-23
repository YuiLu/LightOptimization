"""Isolated E38-X renderer and O7. No use of historical HDR targets in the objective."""
from pathlib import Path
import argparse
import numpy as np

from blackbox_e38_o_native import (ROOT,W,P,UNITY,EXP,ADAPTER,launch,sources,pinned,insert_once,staged,
                                  basics,cameras,sha,write_frozen)
from blackbox_e38_o_capture import vec

BASE=W/'x'
RENDER=EXP.replace('E32CandidateExperiment','NativeExperimentRendering')


def overlay():
    src=sources()
    exp=src[EXP].decode()
    exp=insert_once(exp,'public string id, case_id, scene, method, target_hash, scene_hash;',r'''public string x_material;
                public int[] x_samples;
                public Vector3[] x_dir,x_pos,x_objects;
                public float x_range,x_power;
                public XSource[] x_rig;
                public bool x_edits;
                public string id, case_id, scene, method, target_hash, scene_hash;''')
    exp=insert_once(exp,'int adapted = authoredE35 ? E35PrepareMaterials(transientMaterials) : 0;',
                   'int adapted = XMaterials(task.x_material,transientMaterials); XObjects(task);')
    exp=insert_once(exp,'case "e38-check":',r'''case "x-geometry": XGeometry(scene,task,dir); break;
                                case "x-basis": XBasis(scene,task,dir); break;
                                case "x-render": XRender(scene,task,dir); break;
                                case "x-lm":
                                    if(task.x_samples.Length!=task.views.Length*10000 ||
                                       task.x_samples.Distinct().Count()!=task.x_samples.Length)
                                        throw new InvalidDataException("Unpaired samples");
                                    NativeExperimentRendering.XChannels=task.x_samples.SelectMany(
                                        pix=>new[]{3*pix,3*pix+1,3*pix+2}).ToArray();
                                    try { RunArm(scene,root,task,dir,watch,(_,_)=>task.rig); }
                                    finally { NativeExperimentRendering.XChannels=null; }
                                    break;
                                case "e38-check":''')
    exp=insert_once(exp,'Save(dir, "scene.json", scene.Receipt);',
                   'XTime(scene,dir,watch);\n                            Save(dir, "scene.json", scene.Receipt);')
    src[EXP]=(exp+'\n'+(ROOT/'mvp/E38X.cs').read_text(encoding='utf8')).encode()
    adapter=src[ADAPTER].decode().replace('Log = new FrameObjective(Target, Mapping.SignedLog, Scale);',
                                         'Log = new FrameObjective(Target, Mapping.Raw, Scale);')
    # Initial display metric must not re-encode the display-only target.
    adapter=adapter.replace('arm.Target.Select(NativeRenderBackend.Display).ToArray()', 'arm.Target')
    src[ADAPTER]=adapter.encode()
    module=src[RENDER].decode()
    module=insert_once(module,'internal sealed class FrameObjective',
                      'internal static int[] XChannels;\n        internal sealed class FrameObjective')
    marker='internal double Evaluate(float[] rgb, float[] residual = null)\n            {'
    module=insert_once(module,marker,marker+r'''
                if (XChannels!=null) {
                    if (residual!=null) Array.Clear(residual,0,residual.Length);
                    double sum=0;
                    double weight0=1/Math.Sqrt(XChannels.Length);
                    foreach(int channel in XChannels) {
                        double error=NativeRenderBackend.Display(rgb[channel])-target[channel];
                        sum+=error*error;
                        if (residual!=null) residual[channel]=(float)(weight0*error);
                    }
                    return sum/XChannels.Length;
                }''')
    # Preserve E31 physical steps, stencils, scaling and trust solver. Only map the
    # anchored radiance to display and sample identical pixels for residual and J.
    marker='internal void Anchor(float[] h, float[] o)\n            {'
    module=insert_once(module,marker,'private float[] xHard,xOff;\n            '+marker+
        '\n                if(XChannels!=null) {xHard=h;xOff=o;return;}')
    marker='internal void Position(float[] p, float[] m, double d, int stencil, float[] result)\n            {'
    module=insert_once(module,marker,marker+r'''
                if (XChannels!=null) {
                    long begin=Stopwatch.GetTimestamp();
                    Array.Clear(result,0,result.Length);
                    double weight=1/(d*Math.Sqrt(XChannels.Length));
                    foreach(int channel in XChannels) {
                        float center=xHard[channel];
                        double P=NativeRenderBackend.Display(center+(p[channel]-xOff[channel]));
                        double H=NativeRenderBackend.Display(center);
                        double M=stencil==1?H:NativeRenderBackend.Display(center+(m[channel]-xOff[channel]));
                        double delta=stencil==3?.5*(P-M):stencil==2?2*(P-H)-.5*(M-H):P-H;
                        result[channel]=(float)(delta*weight);
                    }
                    SubmitSeconds+=SecondsSince(begin);
                    ++Columns;
                    return;
                }''')
    src[RENDER]=module.encode()
    return src


VIEWS=(0,5,6)


def cfg(scene,ident,material='A',views=(0,),**overrides):
    t=basics(scene,ident,views)
    t.update(cameras(scene),x_material=material)
    t.update(overrides)
    return t


def run_jobs(folder,tag,role,tasks):
    assert role in ('e38-check','x-lm','x-basis','x-geometry','x-render')
    if role=='x-lm':
        for t in tasks:
            assert t['views'] in ([0],[0,5,6])
            assert t.get('x_rig') is None and t.get('pool_override') is None
            data=(folder/'targets'/(t['case_id']+'.rgb')).read_bytes()
            assert sha(data)==t['target_hash']
            assert len(data)==448*256*3*len(t['views'])*4
            y=np.frombuffer(data,'<f4')
            assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1.00001
    folder.mkdir(parents=True,exist_ok=True)
    return launch(UNITY,P,folder,tag,tasks,4,role)


def compile_x():
    import blackbox_e38_o_compile as checker
    checker.sources=overlay
    checker.W=BASE
    checker.compile_overlay((ROOT.parent/'LightOptimization/Light').resolve(),UNITY)


def prepare_geometry():
    from blackbox_e38_o_capture import geometry
    import blackbox_e38_o_capture as c
    jobs=[cfg(s,s+'-'+str(v),views=[v]) for s in ('room','complex') for v in VIEWS]
    with staged(P,overlay()):
        root=run_jobs(BASE,'geometry','x-geometry',jobs)
    old=c.A,c.POSES
    try:
        c.A=BASE
        c.POSES=dict(c.POSES)
        for t in jobs:
            dest=root/t['id']/'surface.npz'
            if dest.exists():
                continue
            import time
            start=time.perf_counter()
            surf=geometry(t['id'])
            np.savez(dest,**surf,seconds=time.perf_counter()-start)
            print(t['id'],surf['area'],flush=True)
    finally:
        c.A,c.POSES=old


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['compile','geometry'])
    step=parser.parse_args().step
    if step=='compile':
        compile_x()
    elif step=='geometry':
        prepare_geometry()
