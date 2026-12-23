"""Offline P0-X diagnostics on sealed returns and separately identified historical probes."""
import gc
import json
import torch
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.spatial import cKDTree

from blackbox_e38_o_x import (BASE,EVAL,BLIND,DEV,OUTPUT,CONDITIONS,SCENES,VIEWS,
    csv_out,load,read_rgb,geometries,load_view)
from blackbox_e38_o_x_eval import arr,OBS,image
from blackbox_e38_o_autolight import rig
from blackbox_e38_o_evaluate import display
from e38_x_search import point_rig
from e38_autolight_proxy import display as curve


def relative(x,y):
    return np.linalg.norm(x-y)/max(1e-12,np.linalg.norm(y))


def edge(directory,view):
    x=read_rgb(directory/'full.rgb')[view]
    boundary=np.zeros((256,448),bool)
    for j in range(1,8):
        d=x-read_rgb(directory/f'dim{j}.rgb')[view]
        active=(np.linalg.norm(d,axis=-1)>1e-6).reshape(256,448)
        boundary|=maximum_filter(active,3)^minimum_filter(active,3)
    return boundary.ravel()


def state(initial,p):
    u=p.x.new_tensor(arr(initial))
    u[:,3]=u[:,3].log()
    return u.requires_grad_()


def view(s,v,folder,device):
    g=geometries(s,[v])[0]
    rgb=np.fromfile(folder/(s+'-'+str(v))/'basis.f32','<f4').reshape(-1,10000,3)
    return load_view(s,g,rgb,True,device),g


def display_jac(p,u):
    # Finite differences in metres and log power, computed after scoring. Not solver columns.
    probes=[]
    def f(q):
        return p.rgb(point_rig(q))
    with torch.no_grad():
        for j in range(28):
            step=torch.zeros_like(u)
            step.view(-1)[j]=.002
            col=(f(u+step)-f(u-step))/.004
            probes.append(col.flatten())
        return torch.stack(probes).T.detach().cpu().numpy().astype('f8')


def diagnostics(device='cuda'):
    data=load(EVAL/'sealed-90.json')
    report=[]; info=[]; controls=[]; neutral=[]; mismatch=[]
    for s in SCENES:
        for c in CONDITIONS:
            path=BLIND/c
            before=geometries(s,[0])[0]
            nearest=cKDTree(before['x'][before['depth']>0])
            views=[]
            for v in (VIEWS if c=='AA' else [0]):
                p,g=view(s,v,path/'acquire',device)
                ids=g['ids']
                is_old=nearest.query(g['x'][ids])[0]<=.02
                views.append((p,ids,is_old))
            print('project diagnostics',s,c,flush=True)
            for t in data:
                if t['scene']!=s or t['condition'].replace('/','')!=c or 'rig' not in t:
                    continue
                key=t['blind_id']+'-'+c
                tag=t['id']
                mat=c[-1]
                estimate=EVAL/'deploy'/(tag+'-'+mat)
                if not (estimate/'full.rgb').is_file():
                    continue
                native=read_rgb(estimate/'full.rgb')
                with torch.no_grad():
                    p,ids,_=views[0]
                    p.local_shadows=t['method']!='AL-U1'
                    r=point_rig(state(t['rig'],p)) if t['fixed'] else rig(t['rig'],p.x)
                    pred=p.linear(r).cpu().numpy()
                    actual=native[0,ids]
                    received=read_rgb(path/'targets'/(key+'-1.rgb'))[0]
                    reference=EVAL/'deploy'/(t['blind_id']+'-ref-'+mat)
                    border=edge(reference,0)[ids]
                    report.append(dict(id=tag,source='fitted_camera',points=len(ids),edge_n=border.sum(),
                        rel_l2=relative(pred,actual),edge_rel=relative(pred[border],actual[border]),
                        interior_rel=relative(pred[~border],actual[~border]),
                        proxy_display_mse=np.mean((display(pred)-received[ids])**2),
                        native_display_mse=np.mean((display(native[0])-received)**2),
                        native_sample_mse=np.mean((display(actual)-received[ids])**2),
                        display_forward_gap=np.mean((display(pred)-display(actual))**2)))
                    p.local_shadows=True
                fixed=EVAL/'deploy'/(tag+'-D')
                gt=EVAL/'deploy'/(t['blind_id']+'-ref-D')
                if (fixed/'full.rgb').exists():
                    a=image(fixed)
                    b=image(gt)
                    for j,v in enumerate(OBS):
                        mask=edge(reference,j)
                        neutral.append(dict(id=tag,view=v,edge=int(mask.sum()),linear_rel=relative(a[j],b[j]),
                            boundary=relative(a[j,mask],b[j,mask]),interior=relative(a[j,~mask],b[j,~mask])))
                if c=='AA' and t['method']=='AL7-3':
                    initial=load(path/'starts'/(key+'.json'))['rig']
                    target=read_rgb(path/'targets'/(key+'-3.rgb'))
                    gradients=[]; weak=[]; losses=[]; seen=[]
                    for j,(p,ids,old) in enumerate(views):
                        u=state(initial,p)
                        err=(p.rgb(point_rig(u))-p.x.new_tensor(target[j,ids])).square().mean(-1)
                        grad,=torch.autograd.grad(err.mean(),u)
                        gradients.append(grad.detach().cpu().numpy().ravel())
                        losses.append(err.detach().cpu().numpy())
                        seen.append(old)
                        jac=display_jac(p,u)
                        if not j:
                            _,singular,vh=np.linalg.svd(jac,full_matrices=False)
                            direction=vh[-1]
                        weak.append(np.linalg.norm(jac@direction))
                    for j,v in enumerate(VIEWS):
                        a,b=gradients[0],gradients[j]
                        old=seen[j]
                        info.append(dict(id=t['blind_id'],view=v,basis='shared S0 / H proxy',weak_response=weak[j],
                            gradient_norm=np.linalg.norm(b),cosine_to_V0=(a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-15),
                            seen=int(old.sum()),novel=int((~old).sum()),loss_seen=np.mean(losses[j][old]) if old.any() else None,
                            loss_novel=np.mean(losses[j][~old]) if not old.all() else None,
                            direction=json.dumps(direction.tolist())))
            del views,p
            gc.collect()
            torch.cuda.empty_cache()
        old,g=view(s,0,DEV/'dev-basis-A',device)
        from blackbox_e38_o_native import B
        q=load(B/'B-model-C3'/(s+'-exact')/'result.json')['initial']
        with torch.no_grad():
            fixed=point_rig(state(q,old))
            y=old.linear(fixed).cpu().numpy()
            for m in 'ABC':
                fresh,_=view(s,0,DEV/('dev-basis-'+m),device)
                fit=fresh.linear(fixed).cpu().numpy()
                actual=read_rgb(DEV/'dev-render-1'/(s+'-'+m)/'full.rgb')[0,g['ids']]
                controls.append(dict(scene=s,material=m,view=0,probe='historical_exact',
                    stale_rel=relative(y,actual),fresh_rel=relative(fit,actual),
                    stale_display_mse=np.mean((display(y)-display(actual))**2),
                    fresh_display_mse=np.mean((display(fit)-display(actual))**2)))
                del fresh
    for name,items in [('x-forward',report),('x-information',info),('x-neutral',neutral),('x-reacquire',controls)]:
        csv_out('autolight/'+name+'.csv',items)


if __name__=='__main__':
    torch.set_num_threads(2)
    diagnostics()
