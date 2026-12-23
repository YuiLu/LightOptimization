"""Post-lock native diagnostics. Neither these draws nor held views are inputs to search."""
import json
import numpy as np
import torch
from PIL import Image

from blackbox_e38_o_capture import (A, OUT, WIDTH, HEIGHT, AL, task, read, lighting, compose, draw,
                                     light, sha, display)
from blackbox_e38_o_autolight import configurations, label
from blackbox_e38_o_batch import PAPER, checked_launch
from blackbox_e38_o_inputs import csv_out
from e38_autolight_proxy import agreement


def encode(v):
    u=np.maximum(np.asarray(v),0.)
    return np.where(u<=.0031308,12.92*u,np.where(u<=1,1.055*u**(1/2.4)-.055,u**(1/2.2)))


def rel(u,v):
    return float(np.linalg.norm(u-v)/max(1e-15,np.linalg.norm(v)))


def deployment(q):
    g=np.asarray(q['global_rgb']).copy()
    g[:3]=encode(g[:3])
    return lighting(dict(q,global_rgb=g.tolist()))


def draws(ident,view,rig):
    return dict(task(view,'deployment',draws=deployment(rig)),id=ident+'-'+view)


def support(scores):
    # Exploratory sensitivity only. Preserve undefined eta in the primary column.
    averages=[]
    for t in ('coverage_terms','precision_terms'):
        a=[term['agreement'] for term in scores[t] if term['denominator']>0]
        if not a:
            return None
        averages.append(np.mean(a))
    c,p=averages
    return float(2*c*p/(c+p)) if c+p>0 else 0.


def cases():
    for name,kind,x,phi,section in configurations():
        if kind!='gt':
            continue
        ident=label(name,kind,x,phi)
        dest=PAPER/ident
        q=read(dest/'solution.json')
        assert sha((dest/'cycles.jsonl').read_bytes())==q['cycles_sha256']
        yield ident,name,name,'fit',q
        if section=='primary':
            assert (dest/'held.json').is_file()
            for k in (3,4):
                yield ident,name,name.split('-')[0]+'-'+str(k),'held',q
            events=[json.loads(v) for v in (dest/'cycles.jsonl').read_bytes().splitlines()]
            for event in events:
                if event['stage']=='cycle':
                    r=event['rig']
                    yield ident+'-c'+str(event['cycle']),name,name,'cycle',dict(r,global_rgb=r['global'])


def radiance(directory):
    return np.memmap(directory/'radiance.f32',dtype='<f4',mode='r').reshape(-1,WIDTH*HEIGHT,3)


def controls(name):
    pred=read(PAPER/label(name,'gt',.03,.04)/'solution.json')
    g=np.asarray(pred['global_rgb'])
    baseline=deployment(pred)
    checks=[draw(),draw(ambient=np.ones((3,3)))]
    for t in (.001,.01,.05,.18,.5,1.):
        checks.extend(draw(ambient=np.full((3,3),y)) for y in (t,encode(t)))
    checks.extend([draw(ambient=encode(g[:3])),baseline[1],
                   draw(light('main',g[3],direction=-g[4]),ambient=encode(g[:3]))])
    return dict(task(name,'deployment',draws=checks),id=name+'-control')


def color_test(path,name):
    a=radiance(path/(name+'-control')).astype(float)
    ids=np.load(A/'geometry'/name/'surface.npz')['ids']
    base=(a[1]-a[0])[ids]
    for i,v in enumerate((.001,.01,.05,.18,.5,1.)):
        std=base*v
        direct=(a[2+2*i]-a[0])[ids]
        corrected=(a[3+2*i]-a[0])[ids]
        yield dict(view=name,linear=v,inspector=encode(v).item(),uncorrected_rel=rel(direct,std),
                   corrected_rel=rel(corrected,std),native_peak=corrected.max(),
                   display_peak=display(torch.tensor(corrected.max())).item(),
                   energy_ref=np.linalg.norm(std),energy_direct=np.linalg.norm(direct),
                   energy_corrected=np.linalg.norm(corrected))


def main():
    torch.set_num_threads(2)
    trials=list(cases())
    jobs=[draws(k,v,q) for k,n,v,split,q in trials]+[controls(n) for n in AL]
    assert len(set(t['id'] for t in jobs))==len(jobs)
    path=checked_launch('ambient-replay-v1',jobs)
    csv_out('autolight/ambient-calibration.csv',[r for n in AL for r in color_test(path,n)])
    out=[]; terms=[]; shadows=[]
    for ident,name,v,split,q in trials:
        gt=read(A/'evaluation'/f'{name}.json')
        ref=A/(('ref-held-' if split=='held' else 'gt-')+name)/v
        job=path/(ident+'-'+v)
        with np.load(A/'geometry'/v/'surface.npz') as geo:
            ids=geo['ids']
            truth,c0=compose(ref,geo,gt)
            fit,c1=compose(job,geo,q)
            metrics=agreement(c0[ids],c1[ids])
            if split!='held':
                assert np.array_equal(truth.astype('f4'),np.load(A/'targets'/name/'display.npy'))
            err=float(np.mean((truth-fit)**2))
            delta=prior=None
            if split!='cycle':
                original=A/('score-paper-'+ident+('-held' if split=='held' else ''))/v
                old=radiance(original)
                new=radiance(job)
                delta=max(float(np.max(abs(old[2:]-new[2:]),initial=0.)),float(np.max(abs(old[0]-new[0]))))
                pred=np.load(PAPER/ident/('deployment-'+v+'.npy'))
                prior=float(np.mean((pred-truth)**2))
            meta=read(job/'meta.json')
            out.append(dict(id=ident,source=name,view=v,split=split,lamps=len(q['local']),
                 original_display_mse=prior,encoded_display_mse=err,
                 local_or_dark_max_abs=delta,eta=metrics['eta'],coverage=metrics['coverage'],
                 precision=metrics['precision'],eta_nonzero_only=support(metrics),
                 zero_gt=sum(t['denominator']==0 for t in metrics['coverage_terms']),
                 zero_estimate=sum(t['denominator']==0 for t in metrics['precision_terms']),
                 render_s=meta['render_s'],readback_s=meta['readback_s'],images=meta['images'],
                 raw_sha256=sha((job/'radiance.f32').read_bytes())))
            for side in ('coverage','precision'):
                terms.extend(dict(id=ident,view=v,side=side,lamp=i+1,**term)
                     for i,term in enumerate(metrics[side+'_terms']))
            if split=='fit' and ident==label(name,'gt',.03,.04):
                check=radiance(path/(name+'-control'))
                assert np.max(abs(new[1]-check[-2]))<=1e-6
                # Reuse the identical local/fog layers, substitute the actually rendered global draw.
                from e38_autolight_proxy import fog
                from blackbox_e38_o_capture import LAYERS
                tau,w,d,gamma=fog(torch.from_numpy(geo['x']),torch.from_numpy(geo['eye']),LAYERS)
                g=np.asarray(q['global_rgb'])
                air=w.numpy()@g[5:]*(1+gamma*(d.numpy()@g[4])**2)[:,None]
                def compose_control(i):
                    a=tau.numpy()*check[i]+air+c1.sum(axis=1)
                    a[geo['depth']==0]=new[0,geo['depth']==0]
                    return display(torch.from_numpy(a)).numpy()
                np.testing.assert_allclose(fit,compose_control(-2),atol=1e-6,rtol=1e-6)
                no_main=compose_control(-3)
                no_shadow=compose_control(-1)
                shadows.append(dict(view=name,rgb_peak=g[3].max(),original=prior,encoded=err,
                    main_off=np.mean((no_main-truth)**2),main_unshadowed=np.mean((no_shadow-truth)**2),
                    hard_direct_l2=np.linalg.norm((check[-2]-check[-3])[ids]),
                    unshadowed_direct_l2=np.linalg.norm((check[-1]-check[-3])[ids])))
                tile=np.concatenate([np.clip(np.rint(255*a.reshape(HEIGHT,WIDTH,3)),0,255).astype('u1')[::-1]
                                     for a in (truth,pred,fit,no_main)],axis=1)
                Image.fromarray(tile).save(OUT/'frames'/(name+'-controls.png'))
        print(ident,v,err,metrics['eta'],delta,flush=True)
    csv_out('autolight/redeployment.csv',out)
    csv_out('autolight/redeployment-terms.csv',terms)
    csv_out('autolight/main-light-control.csv',shadows)


if __name__=='__main__':
    main()
