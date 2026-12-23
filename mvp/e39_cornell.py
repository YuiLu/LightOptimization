"""P0-F. Frozen Cornell return. Hard/off at fixed wattage, and yaw/elevation probes."""
import io,sys,json,zipfile
import numpy as np
import torch
from PIL import Image
from e39_replay import A,D,W,out,rows,sha,read
import blackbox_e38_o_capture as c
from blackbox_e38_o_redeploy import encode,deployment
from blackbox_e38_o_autolight import rig
from blackbox_e38_o_evaluate import display
from e38_autolight_proxy import unit,fog

NAME='cornell-0'
KEY=NAME+'-gt-xi3-phi4'
F=W/'F/main'
c.A=F


def frozen():
    with zipfile.ZipFile(A/'receipts.zip') as z:
        return json.loads(z.read('returns/'+KEY+'/solution.json'))


def experiments(q):
    g=np.asarray(q['global_rgb'])
    v=g[4]/np.linalg.norm(g[4])
    az,el=np.arctan2(v[0],v[2]),np.arcsin(v[1])
    for axis,angles in [('scale',[0]),('yaw',[-3,-1,1,3]),('elevation',[-3,-1,1,3])]:
        for angle in angles:
            a=az+(np.deg2rad(angle) if axis=='yaw' else 0)
            e=el+(np.deg2rad(angle) if axis=='elevation' else 0)
            u=[np.cos(e)*np.sin(a),np.sin(e),np.cos(e)*np.cos(a)] if angle else g[4]
            for scale in ([0,.25,.5,1] if axis=='scale' else [1]):
                for hard in [False,True]:
                    yield dict(axis=axis,degrees=angle,multiplier=scale,hard=hard),np.array(u)


def acquire():
    q=frozen()
    g=np.asarray(q['global_rgb'])
    c.launch('geometry',[c.task(NAME,'mesh')])
    path=F/'geometry'/NAME
    audit=next(r for r in rows(A/'capture-audit.csv') if r['name']==NAME)
    assert sha((path/'triangles.f32').read_bytes())==audit['geometry_sha']
    if not (path/'surface.npz').exists():
        np.savez(path/'surface.npz',**c.geometry(NAME))
    geo=np.load(path/'surface.npz')
    jobs=[c.bases(NAME,geo)]
    def job(ident,lights):
        return dict(c.task(NAME,'deployment',draws=lights),id=ident)
    jobs.append(job('original',c.lighting(c.design(NAME))))
    jobs.append(job('frozen',deployment(q)))
    sweep=[c.draw(ambient=encode(g[:3]))]
    for rec,u in experiments(q):
        lighting=[c.light('main',g[3]*rec['multiplier'],direction=-u,hard=rec['hard'])] if rec['multiplier'] else []
        sweep.append(c.draw(*lighting,ambient=encode(g[:3])))
    jobs.append(job('sweep',sweep))
    c.launch('usage-256',jobs)


@torch.no_grad()
def measure(device='cuda'):
    torch.set_num_threads(2)
    q=frozen()
    p,geo,_=c.create_proxy(NAME,device)
    ids=geo['ids']
    g=np.asarray(q['global_rgb'])
    r=rig(q,p.x)
    inputs=F/'usage-256'
    truth,_=c.compose(inputs/'original',geo,c.design(NAME))
    with io.BytesIO() as buf:
        np.save(buf,truth.astype('<f4'))
        assert sha(buf.getvalue())==next(v['gt_display_sha'] for v in rows(A/'capture-audit.csv') if v['name']==NAME)
    _,local=c.compose(inputs/'frozen',geo,q)
    tau,w,d,gamma=fog(torch.from_numpy(geo['x']),torch.from_numpy(geo['eye']),c.LAYERS)
    # Hold atmospheric scattering direction fixed to isolate only direct illumination.
    air=w.numpy()@g[5:]*(1+gamma*(d.numpy()@g[4])**2)[:,None]
    base=local.sum(1)+air
    tau=tau.numpy()
    dark=geo['depth']==0
    emitted=np.fromfile(inputs/'frozen/radiance.f32','<f4',count=truth.size).reshape(-1,3)
    h=np.fromfile(inputs/'sweep/radiance.f32','<f4').reshape(-1,len(truth),3)
    assert np.isfinite(h).all()
    tilde=r.global_.clone()
    tilde[3]=0
    p0=p.global_part(tilde)+p.contributions(r).sum(1)
    results=[]
    pin=[]
    for j,(rec,vec) in enumerate(experiments(q),1):
        u=unit(p.x.new_tensor(vec)).expand(len(ids),1,3)
        raw=p.main(u)[:,0]*r.global_[3]*rec['multiplier']
        visibility=p.visibility(u).reshape(-1,1)
        direct=raw*visibility if rec['hard'] else raw
        prediction=c.display(p0+direct*p.fog[0]).cpu().numpy()
        native=base+tau*h[j]
        native[dark]=emitted[dark]
        photo=display(native)
        delta=h[j,ids].astype(float)-h[0,ids]
        proxy=direct.cpu().numpy()
        if not rec['hard']:
            unshaded=delta
        norm=np.linalg.norm
        def visible(a,b):
            ok=norm(b,axis=-1)>1e-6
            return np.mean(norm(a,axis=-1)[ok]/norm(b,axis=-1)[ok]) if ok.any() else None
        results.append(dict(**rec,view=NAME,direction=json.dumps(vec.tolist()),samples=len(ids),
            native_direct_l2=norm(delta),proxy_direct_l2=norm(proxy),native_peak=delta.max(),proxy_peak=proxy.max(),
            direct_gap_l2=norm(delta-proxy),native_visibility=visible(delta,unshaded),
            proxy_visibility=visible(proxy,raw.cpu().numpy()),proxy_geometry_visibility=visibility.mean().item(),
            native_clip_fraction=np.mean(photo[ids]>=254.5/255),proxy_clip_fraction=np.mean(prediction>=254.5/255),
            native_display_mse=np.mean((photo-truth)**2),native_sample_mse=np.mean((photo[ids]-truth[ids])**2),
            proxy_display_mse=np.mean((prediction-truth[ids])**2),display_gap=np.mean((photo[ids]-prediction)**2),
            raw_sha=sha(h[j].tobytes())))
        if rec['axis']=='scale' and rec['multiplier'] in (0,1) and rec['hard']:
            pin.append(photo)
            if rec['multiplier']==1:
                np.savez_compressed(F/'direct.npz',native=delta,proxy=proxy,pixels=ids)
        if rec['axis']=='scale' and rec['multiplier']==1 and not rec['hard']:
            off=photo
    out('main-light.csv',results)
    np.savez_compressed(F/'illustration.npz',target=truth,hard=pin[1],off=off,no_main=pin[0])
    print('Cornell full display MSE, native and proxy direct norms')
    for row in results[:8]:
        print(row['multiplier'],row['hard'],row['native_display_mse'],row['native_direct_l2'],row['proxy_direct_l2'])


if __name__=='__main__':
    if sys.argv[1]=='acquire': acquire()
    if sys.argv[1]=='measure': measure('cpu' if '--cpu' in sys.argv else 'cuda')
