"""Post-seal component diagnostics on already rendered frames, without timed GPU work."""
import numpy as np
import torch
from blackbox_e38_o_native import B, E, load, csv_out, rig_f32
from blackbox_e38_o_probes import read_frame
from blackbox_e38_o_autolight import rig, label
from blackbox_e38_o_capture import A, AL, WIDTH, HEIGHT, read, compose, create_proxy
from blackbox_e38_o_batch import PAPER
from e38_autolight_proxy import agreement


def rel(x,y):
    return float(np.linalg.norm(x-y)/max(1e-15,np.linalg.norm(y)))


def transfer_probe(p,geo,name):
    from scipy.ndimage import maximum_filter,minimum_filter
    scene=name.split('-')[0]
    root=E/'B-endpoints'/(scene+'-exact')
    values=np.fromstring((B/'B-model-C3'/(scene+'-exact')/'first-center.csv').read_text().splitlines()[0],
                         sep=';').reshape(7,4)
    index=load(E/'B-index.json')[scene+'-exact']
    q=dict(global_rgb=np.zeros((8,3)).tolist(),local=[[*l[:3],*([l[3]/2]*3),9.,1.,0.,0.,1.,20.,40.]
                for l in values],spot=[False]*7)
    r=rig(q,p.x)
    p.urp=True
    p.fog=(torch.ones_like(p.fog[0]),*p.fog[1:])
    p.local_shadows=False
    off=p.contributions(r).cpu().numpy()
    p.local_shadows=True
    hard=p.contributions(r).cpu().numpy()
    base=read_frame(root/'0-0.rgb')[0].reshape(-1,3)
    ids=geo['ids']
    for i in range(7):
        j=next(j for j,row in enumerate(index) if row['probe']==f'{i+1}-half')
        y=base-read_frame(root/f'{j}-0.rgb')[0].reshape(-1,3)
        energy=np.linalg.norm(y,axis=-1).reshape(HEIGHT,WIDTH)
        signal=energy>1e-6
        edge=(maximum_filter(signal,3)^minimum_filter(signal,3)).ravel()[ids]
        truth=y[ids]
        yield dict(view=name,state='historical_exact',lamp=i+1,n=len(ids),dim_l2=np.linalg.norm(truth),
            error_no_shadow=rel(off[:,i],truth),error_shadow=rel(hard[:,i],truth),
            masked_error_shadow_edge=rel(hard[edge,i],truth[edge]),edge_points=sum(edge),
            masked_error_shadow_interior=rel(hard[~edge,i],truth[~edge]))


def forward(device='cpu'):
    rows=[]; lighting=[]; hard=[]
    for name in AL:
        p,geo,_=create_proxy(name,device)
        if device=='cuda':
            p.main.fused=p.local.fused=True
        ids=geo['ids']
        truth=read(A/'evaluation'/f'{name}.json')
        path=PAPER/label(name,'gt',.03,.04)
        fitted=read(path/'solution.json')
        branches=[('GT',truth,A/('gt-'+name)/name),('estimate',fitted,A/('score-paper-'+path.name)/name)]
        for which,q,folder in branches:
            known,c=compose(folder,geo,q)
            r=rig(q,p.x)
            actual=known[ids]
            local=c[ids]
            guess=p.rgb(r).detach().cpu().numpy()
            pred=p.contributions(r).detach().cpu().numpy()
            self_score=agreement(local,local)
            rows.append(dict(view=name,state=which,display_mse=float(np.mean((guess-actual)**2)),
                     local_rel_l2=rel(pred.sum(1),local.sum(1)),per_light_rel_l2=rel(pred,local),
                     zero_gt=sum(t['denominator']==0 for t in self_score['coverage_terms']),
                     local_visible=int((local.sum(1).max(1)>1e-9).sum()),self_eta=self_score['eta'],
                     openness=float(p.visibility.depth.isinf().float().mean()),
                     fraction_saturated=float((actual>=.99).mean())))
            tau=p.fog[0].cpu().numpy()
            raw=np.fromfile(folder/'radiance.f32','<f4').reshape(-1,WIDTH*HEIGHT,3)
            native=tau*raw[1,ids]
            gf=r.global_
            u=gf[4][None,None,:].expand(len(ids),1,3)
            direct=p.main(u)[:,0]*gf[3]*p.visibility(u)
            ambient=(p.ambient*gf[:3]).sum(1)
            glob=(p.emitted+direct+ambient).cpu().numpy()*tau
            lighting.append(dict(view=name,state=which,global_rel_l2=rel(glob,native),
                global_native_l2=np.linalg.norm(native),global_proxy_l2=np.linalg.norm(glob),
                proxy_direct_l2=np.linalg.norm(direct.cpu().numpy()),proxy_ambient_l2=np.linalg.norm(ambient.cpu().numpy()),
                main_strength_max=float(gf[3].max()),visibility_mean=float(p.visibility(u).mean()),
                gt_effective_pixels=len(ids),local_native_l2=np.linalg.norm(local.sum(1)),
                local_proxy_l2=np.linalg.norm(pred.sum(1))))
        if name in ('complex-0','room-0'):
            hard.extend(transfer_probe(p,geo,name))
        print(name,rows[-1]['display_mse'],lighting[-1]['global_rel_l2'],flush=True)
        del p,geo
        if device=='cuda':
            torch.cuda.empty_cache()
    csv_out('autolight/forward-native.csv',rows)
    csv_out('autolight/forward-global.csv',lighting)
    csv_out('autolight/hard-development.csv',hard)


if __name__=='__main__':
    torch.set_num_threads(1)
    forward()
