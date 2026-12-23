"""Post-seal implementation sensitivity on a single named development view."""
import json
import torch
import numpy as np
from blackbox_e38_o_capture import A,OUT,task,compose,read,sha,write_frozen
from blackbox_e38_o_autolight import init,label,Search,Settings
from blackbox_e38_o_redeploy import deployment,support
from blackbox_e38_o_batch import PAPER,checked_launch
from blackbox_e38_o_inputs import csv_out
from e38_autolight_proxy import agreement


def run():
    torch.set_num_threads(4)
    name='complex-0'
    cases={'default':{},'narrower':dict(ratio_tolerance=.015),
           'wider':dict(ratio_tolerance=.06),'grid':dict(distances=(1.,2.,4.,8.),
           ranges=(1.5,3.,5.),angles=((10.,25.),(20.,45.),(35.,65.),(60.,100.))),
           'brightness':dict(brightness_steps=10)}
    p,g,info=init(name,256,'cuda')
    path=A/'sensitivity'
    path.mkdir(exist_ok=True)
    sealed=PAPER/label(name,'gt',.03,.04)
    inputs=np.load(A/'targets'/name/'display.npy')
    y=p.x.new_tensor(inputs[g['ids']])
    runs={}
    for tag,opts in cases.items():
        file=path/(tag+'.json')
        if tag=='default':
            q=read(sealed/'solution.json')
        elif file.exists():
            q=read(file)
        else:
            torch.cuda.empty_cache()
            engine=Search(p,y,settings=Settings(**opts))
            r=engine.run()
            trace=path/(tag+'.jsonl')
            trace.write_bytes(b''.join((json.dumps(t,allow_nan=False)+'\n').encode() for t in engine.trace))
            q=r.export()
            q.update(global_rgb=q.pop('global'),proxy_loss=float(engine.loss(r)),optimizer_s=engine.trace[-1]['elapsed'],
                     cycles_sha256=sha(trace.read_bytes()))
            write_frozen(file,q)
        runs[tag]=q
        print(tag,len(q['local']),q['optimizer_s'],flush=True)
    out=checked_launch('compare-search',[dict(task(name,'deployment',draws=deployment(q)),id=tag)
                                          for tag,q in runs.items()])
    truth=read(A/'evaluation'/f'{name}.json')
    target,c0=compose(A/('gt-'+name)/name,g,truth)
    table=[]
    for tag,q in runs.items():
        fit,c1=compose(out/tag,g,q)
        metrics=agreement(c0[g['ids']],c1[g['ids']])
        table.append(dict(view=name,variant=tag,options=json.dumps(cases[tag]),
            local=len(q['local']),optimizer_s=q['optimizer_s'],proxy=q['proxy_loss'],
            eta=metrics['eta'],eta_nonzero_only=support(metrics),encoded_display_mse=np.mean((fit-target)**2),
            trace=q['cycles_sha256']))
    csv_out('autolight/search-sensitivity.csv',table)


if __name__=='__main__':
    run()
