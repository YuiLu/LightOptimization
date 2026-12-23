"""Supplementary AL-Full audits on non-blind fixtures. Run serially after primary returns."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import shift
from PIL import Image
import torch
from blackbox_e38_o_capture import (A, OUT, WIDTH, HEIGHT, AL, K, task, stage, launch, read, design,
    bases, compose, draw, light, POSES, sha, display, write_frozen)
from blackbox_e38_o_autolight import init,rig,label
from blackbox_e38_o_batch import PAPER,mirror,checked_launch
from blackbox_e38_o_inputs import csv_out
from e38_autolight_proxy import agreement
from e38_autolight_registration import align,roma_matches

AUDIT=A/'audit'
Q=[32,64,128,256,512,1024]


def rel(x,y):
    return float(np.linalg.norm(x-y)/max(1e-15,np.linalg.norm(y)))


def chart(folder):
    # Oracle self-comparison is an offline diagnostic and never passed to the optimizer.
    tests=[]
    for name in AL:
        truth=read(A/'evaluation'/f'{name}.json')
        path=PAPER/label(name,'gt',.03,.04)
        solution=read(path/'solution.json')
        with np.load(A/'geometry'/name/'surface.npz') as g:
            ids=g['ids']
            ref,_=compose(A/('gt-'+name)/name,g,truth)
            fit,_=compose(A/('score-paper-'+path.name)/name,g,solution)
        assert np.array_equal(ref.astype('f4'),np.load(A/'targets'/name/'display.npy'))
        assert np.array_equal(fit.astype('f4'),np.load(path/('deployment-'+name+'.npy')))
        colors=[('reference',ref),('estimate',fit),('abs-error',abs(ref-fit))]
        tile=np.concatenate([np.clip(np.rint(255*a.reshape(HEIGHT,WIDTH,3)),0,255).astype('u1')[::-1] for _,a in colors],axis=1)
        Image.fromarray(tile).save(folder/(name+'.png'))
        tests.append(dict(view=name,fit_display_mse=float(np.mean((ref-fit)**2)),
                     samples_mse=float(np.mean((ref[ids]-fit[ids])**2)),max_error=float(np.max(abs(ref-fit)))))
    csv_out('autolight/display-repeat.csv',tests)


def response_sizes(device):
    name=AL[0]
    with np.load(A/'geometry'/name/'surface.npz') as geo:
        reference=read(A/'evaluation'/f'{name}.json')
        sampled=np.load(A/'targets'/name/'display.npy')[geo['ids']]
        jobs=[]
        for n in Q:
            if n!=256:
                jobs.append(dict(bases(name,geo,n),id='size-'+str(n)))
    result=launch('sweep-direction',jobs)
    measurements=[]
    for n in Q:
        if n!=256:
            mirror(result/('size-'+str(n)),A/f'usage-{n}'/name)
        if device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        p,g,q=init(name,n,device)
        gt=rig(reference,p.x)
        estimate=p.rgb(gt).detach().cpu().numpy()
        row={k:q[k] for k in ('basis','points','main_back','local_back','main_unseen','local_unseen',
                        'angular_coverage','render_s','readback_s','load_s','audit_s','images')}
        row.update(name=name,gt_forward_mse=float(np.mean((sampled-estimate)**2)),
             peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
             rgb_sha256=sha((A/f'usage-{n}'/name/'radiance.f32').read_bytes()))
        measurements.append(row)
        csv_out('autolight/basis-sweep.csv',measurements)
        print(row,flush=True)
        del p,g
        if device=='cuda':
            torch.cuda.empty_cache()


def matching_inputs():
    # Use the separate no-local-light ambient frame for registration, never the fitted result.
    jobs=[]
    for name in AL:
        eye=POSES[name.split('-')[0]][int(name.split('-')[1])][0]
        jobs.append(task(name,'deployment',draws=[draw(),draw(ambient=np.ones((3,3))),
            draw(light('point',[1.,1.,1.],position=eye,radius=90))]))
    return checked_launch('registration-input',jobs)


def matcher(device,weights):
    import romatch
    files=[weights/f for f in ('roma_indoor.pth','dinov2_vitl14_pretrain.pth')]
    assert [q.stat().st_size for q in files]==[445646911,1217586395]
    assert [sha(f.read_bytes()) for f in files]==[
        '4d3dca889ae1ef245123dc62aab914475c7bbf41f2c8002606450fb6cf2d91e6',
        'd5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428']
    blobs=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
    write_frozen(AUDIT/('matcher-'+device+'.json'),dict(files={f.name:sha(f.read_bytes()) for f in files},romatch='0.1.2',
             torch=torch.__version__,coarse=560,upsample=864,device=device,custom_corr=False))
    return romatch.roma_indoor(device=device,weights=blobs[0],dinov2_weights=blobs[1],use_custom_corr=False)


def registration(device,weights,oracle=False):
    if not oracle:
        reference=matching_inputs()
        model=matcher(device,weights)
    rows=[]
    for name in AL:
        with np.load(A/'geometry'/name/'surface.npz') as geo:
            depth=geo['depth'].reshape(HEIGHT,WIDTH)
            k=geo['k']
        if not oracle:
            ambient=np.fromfile(reference/name/'radiance.f32','<f4').reshape(-1,HEIGHT,WIDTH,3)[1]
            unlit=display(torch.from_numpy(ambient)).numpy()
        gt=np.load(A/'targets'/name/'display.npy').reshape(HEIGHT,WIDTH,3)
        y,x=np.indices(depth.shape)
        for dx in (0.,WIDTH*.066):
            t=time.perf_counter()
            target=shift(gt,(0,dx,0),order=1,mode='constant')
            expected=np.stack([x+dx,y],-1)
            if oracle:
                flow=expected
                conf=(x+dx<=WIDTH-1).astype(float)
            else:
                pic=lambda v:Image.fromarray(np.clip(np.rint(255*v),0,255).astype('u1'))
                flow,conf=roma_matches(model,pic(unlit),pic(target),HEIGHT,WIDTH,device)
            output=align(target,depth,k,flow,conf)
            mask=output['confidence']>0
            warped=output['aligned']
            delta=output['displacement']-np.array([dx,0])
            e=np.linalg.norm(delta[mask],axis=1)
            tag='oracle' if oracle else 'roma'
            dest=AUDIT/tag/name
            dest.mkdir(parents=True,exist_ok=True)
            file=dest/('no-shift.npz' if dx==0 else 'shift.npz')
            np.savez_compressed(file,**output)
            rows.append(dict(view=name,source=tag,offset_px=dx,coverage=mask.mean(),
                median_flow_error_px=np.median(e),p95_flow_error_px=np.quantile(e,.95),
                mse_off_same_mask=np.mean((gt[mask]-target[mask])**2),mse_on_same_mask=np.mean((warped[mask]-gt[mask])**2),
                weighted_on=np.average(np.mean((warped-gt)**2,-1),weights=output['confidence']),
                seconds=time.perf_counter()-t,local_sha256=sha(file.read_bytes())))
            print(rows[-1],flush=True)
            csv_out('autolight/registration-'+tag+'.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['chart','forward','sweep','roma','oracle'])
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--weights',type=Path,default=Path('tmp/weights'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True,exist_ok=True)
    if args.action=='chart':
        (OUT/'frames').mkdir(exist_ok=True)
        chart(OUT/'frames')
    if args.action=='forward':
        from e38_autolight_forward import forward
        forward(args.device)
    if args.action=='sweep':
        response_sizes(args.device)
    if args.action in ('roma','oracle'):
        registration(args.device,args.weights,args.action=='oracle')
