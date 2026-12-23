"""Forward checks with two physical reference rigs and frozen evaluation rays.
Use measured point responses on new directions; estimate the specular term by a native
paired shader toggle. Neither the lights nor the samples are optimized.
"""
import gc,sys,time,zipfile,json
import numpy as np
import torch
from scipy.ndimage import maximum_filter,minimum_filter
from e39_replay import ROOT,A,W,D,sha,read,out,rows
from blackbox_e38_o_x_host import P,EXP,overlay,cfg,staged,run_jobs,vec
from blackbox_e38_o_evaluate import display
import blackbox_e38_o_capture as c
from e38_autolight_proxy import basis,fibonacci,fit_basis,Visibility,unit,attenuation
from e38_x_search import Project,point_rig
from e38_x_visibility import Filter

F=W/'F/forward'
SCENES=['room','complex']
MATERIALS={'A':None,'B':None,'C':(.88,.35),'C30':(.3,.35),'C60':(.6,.35),'M00':(.88,0.),'M70':(.88,.7)}
COUNTS=[256,512]


def truth(s):
    with zipfile.ZipFile(A.parent/'solver-receipts.zip') as z:
        return json.loads(z.read('blind/B-model-C3/'+s+'-exact/result.json'))['initial']


def host():
    src=overlay()
    exp=src[EXP].decode()
    before='int adapted = XMaterials(task.x_material,transientMaterials); XObjects(task);'
    assert exp.count(before)==1
    exp=exp.replace(before,r'''int adapted = XMaterials(task.x_material,transientMaterials);
                    if(task.x_material=="C" || task.method=="specOff") {
                        var items=XSurfaces();
                        for(int ii=0;ii<items.Length;++ii) {
                            var ren=items[ii];
                            var m=new Material(ren.sharedMaterial);
                            transientMaterials.Add(m);
                            if (task.x_material=="C" && ii%2==0) {
                                m.SetFloat("_Smoothness", task.x_objects[0].x);
                                m.SetFloat("_Metallic", task.x_objects[0].y);
                            }
                            if(task.method=="specOff") {
                                m.SetFloat("_SpecularHighlights",0); m.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
                            }
                            ren.sharedMaterial=m;
                        }
                    }''')
    # x_objects carries the two material coefficients here, with no insertion.
    exp=exp.replace('Render(rig,"full");',r'''Render(rig,"full");
                var off=scene.Capture(rig,LightShadows.None);
                File.WriteAllBytes(Path.Combine(dir,"unshadowed.rgb"),Pack(off));''')
    src[EXP]=exp.encode()
    return src


def setup():
    with staged(P,host()):
        root=run_jobs(F,'geometry','x-geometry',[cfg(s,s+'-0') for s in SCENES])
    c.A=F
    with zipfile.ZipFile(A/'x-inputs.zip') as z:
        for s in SCENES:
            dst=root/(s+'-0')/'surface.npz'
            if not dst.exists():
                start=time.perf_counter()
                geo=c.geometry(s+'-0')
                np.savez(dst,**geo,seconds=time.perf_counter()-start)
            g=np.load(dst)
            assert z.read('cameras/'+s+'-0/samples.i32')==g['ids'].astype('<i4').tobytes()


def load_geo(s):
    return np.load(F/'geometry'/(s+'-0')/'surface.npz')


def chart(s,n):
    g=load_geo(s)
    xyz=g['x'][g['ids']]
    omega,pos,r,d=basis(xyz,n)
    extra=xyz.mean(0)+d*fibonacci(13)
    # Test positions are not training samples for either basis density.
    assert np.linalg.norm(pos[:,None]-extra,axis=2).min()>1.e-4
    return xyz,omega,pos,r,d,extra


def tag(s,m,spec):
    return f"{s}-{m}-"+('full' if spec else 'specOff')


def render():
    setup()
    jobs=[]; deploy=[]
    for s in SCENES:
        charts={n:chart(s,n) for n in COUNTS}
        for m,q in MATERIALS.items():
            for spec in [True,False]:
                mat=m if m in ('A','B') else 'C'
                name=tag(s,m,spec)
                task=cfg(s,name,mat,method='std' if spec else 'specOff',x_objects=[vec([*(q or (0.,0.)),0.])])
                deploy.append(dict(task,rig=truth(s),x_edits=spec))
                for n,(xyz,omega,pos,r,d,extra) in charts.items():
                    # Point-only fit. Retain one directional sample to exercise the same acquisition path.
                    positions=np.vstack([pos,extra])
                    jobs.append(dict(task,id=f'{name}-{n}',x_samples=load_geo(s)['ids'].tolist(),
                        x_dir=[vec(omega[0])],x_pos=list(map(vec,positions)),x_range=float(r),x_power=float(d*d)))
    with staged(P,host()):
        run_jobs(F,'native','x-render',deploy)
        run_jobs(F,'basis','x-basis',jobs)


def local_model(s,m,n,spec,device,model_only=False):
    xyz,omega,pos,r,d,extra=chart(s,n)
    tensor=lambda a:torch.as_tensor(a,device=device,dtype=torch.float32)
    x=tensor(xyz)
    folder=F/'basis'/(tag(s,m,spec)+'-'+str(n))
    rgb=tensor(np.fromfile(folder/'basis.f32','<f4').reshape(-1,len(x),3))
    assert len(rgb)==n+15 and torch.isfinite(rgb).all()
    # Same cubic spline and side constraints as fit_basis, omitting the unused sun fit.
    from e38_autolight_proxy import Spline
    def delta(positions):
        return tensor(positions)[None,:,:]-x[:,None,:]
    def factor(v):
        return attenuation(v.square().sum(-1),r,1.,True)*d*d
    b=delta(pos)
    y=(rgb[2:n+2].transpose(0,1)-rgb[0][:,None,:])/factor(b)[...,None]
    spline=Spline(unit(b),y)
    spline.fused=device=='cuda'
    def query(v):
        return (spline(unit(v))*factor(v)[...,None]).cpu().numpy()
    ids=np.arange(0,n,n//8)
    replay=query(delta(pos[ids]))
    native=(rgb[2:].transpose(0,1)-rgb[0][:,None,:]).cpu().numpy()
    test=query(delta(extra))
    geo=load_geo(s)
    vis=Visibility(tensor(geo['cubes']))
    visibility=(lambda u,d:Filter.apply(u,d,vis)) if device=='cuda' else vis
    p=Project(x,rgb[0],None,None,spline,(torch.ones_like(x[:,:1]),),visibility,float(geo['area']),
              local_shadows=True,urp=True)
    if model_only: return p
    u=tensor([[*(l['p'][k] for k in 'xyz'),np.log(l['intensity'])] for l in truth(s)])
    rig=point_rig(u)
    predicted=p.linear(rig).cpu().numpy()
    p.local_shadows=False
    off=p.linear(rig).cpu().numpy()
    return dict(rig=predicted,unshadowed=off,train=replay,train_y=native[:,ids],test=test,test_y=native[:,n:])


def image(path):
    return np.fromfile(path,'<f4').reshape(-1,3)


def native(s,m,spec):
    f=F/'native'/tag(s,m,spec)
    ids=load_geo(s)['ids']
    full=image(f/'full.rgb')
    mask=np.zeros((256,448),bool)
    if spec:
        for i in range(7):
            energy=np.linalg.norm(full-image(f/f'dim{i+1}.rgb'),axis=-1)
            on=(energy>1.e-6).reshape(mask.shape)
            mask|=maximum_filter(on,3)^minimum_filter(on,3)
    return dict(rig=full[ids],unshadowed=image(f/'unshadowed.rgb')[ids]),mask.ravel()[ids]


def metric(p,y,ids,base,save=None):
    p,y=p.astype(float),y.astype(float)
    diff=p-y
    err=np.linalg.norm(diff,axis=-1)
    sq=(diff**2).sum()
    denom=(y**2).sum()
    display_sq=np.square(display(p)-display(y)).sum()
    worst=err.reshape(len(ids),-1).max(1).argmax()
    r=dict(**base,count=err.size,sse=sq,reference_ss=denom,linear_rel=np.sqrt(sq/denom) if denom>0 else None,
           display_sse=display_sq,display_mse=display_sq/p.size,
           p50=np.quantile(err,.5),p95=np.quantile(err,.95),p99=np.quantile(err,.99),peak=err.max(),
           peak_row=255-int(ids[worst])//448,peak_col=int(ids[worst])%448)
    if save is not None:
        np.savez_compressed(save,prediction=p.astype('f4'),native=y.astype('f4'),pixels=ids)
    return r


@torch.no_grad()
def measure(device='cuda'):
    torch.set_num_threads(2)
    results=[]
    for s in SCENES:
        idx=load_geo(s)['ids']
        for n in COUNTS:
            for m in MATERIALS:
                predict,cut=[local_model(s,m,n,v,device) for v in (True,False)]
                actual,e=native(s,m,True)
                no,_=native(s,m,False)
                if m=='A': baseline=predict
                for mode in ['train','test','rig','unshadowed']:
                    for part in ('all','specular','no_specular'):
                        def pair(pred,real):
                            return pred[mode],real[mode] if mode in real else pred[mode+'_y']
                        p,y=pair(predict,actual)
                        q,z=pair(cut,no)
                        if part=='specular':
                            p,y=p-q,y-z
                        if part=='no_specular':
                            p,y=q,z
                        zones={'all':np.ones(len(e),bool)}
                        if mode in ('rig','test'): zones.update(boundary=e,interior=~e)
                        for name,zone in zones.items():
                            if zone.any():
                                results.append(metric(p[zone],y[zone],idx[zone],dict(scene=s,material=m,
                                    directions=n,cache='fresh',probe=mode,component=part,region=name)))
                    if mode in ('test','rig'):
                        results.append(metric(baseline[mode],pair(predict,actual)[1],idx,
                            dict(scene=s,material=m,directions=n,cache='A',probe=mode,component='all',region='all')))
                print(s,n,m,'held directions',next(r['linear_rel'] for r in reversed(results) if r['probe']=='test' and r['cache']=='fresh' and r['component']=='all' and r['region']=='all'),flush=True)
                gc.collect()
    out('material-forward.csv',results)


if __name__=='__main__':
    if sys.argv[1]=='render': render()
    if sys.argv[1]=='measure': measure('cpu' if '--cpu' in sys.argv else 'cuda')
