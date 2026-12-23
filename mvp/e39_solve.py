"""Frozen A/A experiment. E38-X objective, selector, stopping and export are reused."""
import sys,time,mmap,struct,threading,subprocess
import numpy as np
import torch
import blackbox_e38_o_x as x
import e38_x_search as search
from e39_host import *
from e39_replay import SPEC,SOURCE
from blackbox_e38_o_x_host import run_jobs
from blackbox_e37_o_preflight import git
from pathlib import Path

ACQ=O/'acquire'
KEYS=[s+'-'+k for s in S for k in ('spread','overlap','weak','occluded')]


def pool(s):
    values=rows(B/'pool'/s/'stream.csv')
    assert len(values)==256 and all(r['source']=='free' and int(r['index'])==i for i,r in enumerate(values))
    return np.array([[r[k] for k in 'xyz'] for r in values],'<f4')


def configure():
    torch.set_num_threads(2)
    x.cfg=cfg
    x.BASE=B
    x.pool=pool
    search.LIMITS.update({s:PROFILES[s][1:3] for s in S})


def physics(s,work,action):
    # Unity is both optimizers' feasibility oracle. No target or scoring information in the channel.
    ack=work/s/'physics.bin'
    status=[]
    def launch_server():
        try: jobs(work,s,'physics39',[cfg(s,'live')])
        except BaseException as e: status.append(e)
    ack=work/s/'live'/'physics.bin'
    assert not ack.exists()
    server=threading.Thread(target=launch_server)
    server.start()
    def wait(pred,t):
        now=time.monotonic()
        while not pred():
            if not server.is_alive() or time.monotonic()-now>t:
                raise RuntimeError('Check local physics client and Unity job '+str(status))
            time.sleep(.0005)
    try:
        wait(lambda:ack.exists() and ack.stat().st_size>=128,180)
        with ack.open('r+b') as f,mmap.mmap(f.fileno(),128) as channel:
            wait(lambda:channel[0]==1,60)
            def valid(points):
                block=points.detach().cpu().numpy().astype('<f4')
                assert block.shape==(7,3) and np.isfinite(block).all()
                channel[8:92]=block.tobytes()
                channel[0:4]=struct.pack('<i',2)
                wait(lambda:channel[0]==1,20)
                mask=channel[4]
                return torch.tensor([bool(mask&(1<<i)) for i in range(7)],device=points.device)
            try:
                search.feasible=lambda boxes,scene,initial:valid
                assert valid(torch.from_numpy(pool(s)[:7])).all()
                assert not valid(torch.full((7,3),-100.)).any()
                action()
            finally:
                channel[:4]=struct.pack('<i',3)
    finally:
        server.join()
    if status: raise status[0]


def acquire():
    with staged(P,overlay()):
        jobs(O,'acquire','x-basis',[x.basis_task(s,v,'A') for s in S for v in T])
        for s in S:
            print(s,[x.prefix(s,n,ACQ)['seconds'] for n in (1,3)],flush=True)


def preflight():
    with staged(P,overlay()):
        objects=read(B/'fixtures-v2.json')
        tasks=[cfg(s,f'{s}-{v}',views=[v],x_objects=objects[s]) for s in S for v in H]
        jobs(B,'insert-v2','x-geometry',tasks)
        if not (B/'ping/museum/live/queries.txt').exists(): physics('museum',B/'ping',lambda:print('Physics preflight passed',flush=True))


if __name__=='__main__' and sys.argv[1] in ('preflight','acquire'):
    configure()
    globals()[sys.argv[1]]()

def digest_map():
    paths=[ROOT/'mvp'/n for n in ('e39_replay.py','e39_host.py','e39_design.py','e39_solve.py',
           'e39_metrics.py','e39_warning.py','E39Native.cs')]
    return {p.name:sha(p.read_bytes().replace(b'\r\n',b'\n')) for p in paths}


def freeze():
    from e39_design import generate,cast
    from e39_metrics import noise
    from datetime import datetime,timezone
    assert all((ACQ/f'{s}-{v}'/'complete').is_file() for s in S for v in T)
    assert (B/'ping/museum/live/queries.txt').read_text()=='2'
    rigs={key:record for s in S for key,record in generate(s).items()}
    assert list(rigs)==KEYS
    meta={}
    for s in S:
        masks=[]
        for v in T+H:
            name=f'{s}-{v}'
            path=B/'geometry'/name
            r=read(path/'scene.json')
            assert r['width']==448 and r['height']==256 and r['range']==9 and r['camera_ids'][0]['id']==v
            item=dict(geometry=sha((path/'triangles.f32').read_bytes()),receipt=r)
            if v in T:
                g=x.geometries(s,[v])[0]
                assert len(np.unique(g['ids']))==10000
                item.update(samples_sha=sha(g['ids'].astype('<i4').tobytes()),acq=x.charge(ACQ/name))
            else:
                insert=B/'insert-v2'/name
                _,idx,_,_,_=cast(insert)
                mask=np.zeros_like(idx,dtype=bool)
                pixel=[]
                for mesh in rows(insert/'mesh.csv'):
                    if 'XProbe' in mesh['path']:
                        start=int(mesh['first_triangle'])
                        zone=(idx>=start)&(idx<start+int(mesh['count']))
                        mask|=zone
                        pixel.append(int(zone.sum()))
                assert len(pixel)==4 and mask.sum()>10,(name,pixel)
                print(name,pixel)
                item['insert_pixels']=pixel
                masks.append(mask)
            meta[name]=item
        packed=np.packbits(masks).tobytes()
        (B/f'{s}.bits').write_bytes(packed)
        meta[s]=dict(mask=sha(packed),pool=sha(pool(s).tobytes()),colliders=rows(B/'inspect'/s/'colliders.csv'))
    write_frozen(E/'rigs.json',rigs)
    limits=noise()
    protocol=dict(experiment='E39-O',spec_sha256=SPEC,baseline=SOURCE,code=digest_map(),overlay={k:sha(v) for k,v in overlay().items()},
        e38_lock=sha((A/'x-lock.json').read_bytes()),assets=sha((B/'import.json').read_bytes()),views=meta,
        gt_hash=sha((E/'rigs.json').read_bytes()),order=KEYS,profiles=PROFILES,objects=read(B/'fixtures-v2.json'),
        gt_rules='PCG64 [39,scene,11] x4096 then [39,scene,class,71]. First free. Spread >=1.35 m, others >=0.7 except overlap 0.15..0.52. Occluded first via Linecast. Weak powers 0.12..7.',
        config='E38 X 7 white 9m, 256 FreeSequence seed 3901. A/A. O7 C3, AL7 Adam. Physics.CheckSphere for both. Process boot separate, full prefix charged.',
        fit=[T[:1],T],held=H,checkpoints=[60,120,300],arms=48,unit='GT',exposure=1,noise=limits,
        risk='Full native HDR V training only. Max cosine. Norm threshold is 3x max per-view repeat L2, numerical floor 1e-12. Tie or abstain -> V0 display MSE -> O7.',
        tie='3x repeat relative response discrepancy for edit and relative gains near zero, 3x score discrepancy for S, floor 1e-12. MSE and share ties at 1e-12.',
        gates=dict(main=1,repeat=3,count=12,correct=9,each=2,over_naive=2,minimum_gain=.15,severe=[.25,.005],
                   mapping_count=8,mapping_each=2,mapping_gain=.5),default='E31')
    write_frozen(D/'protocol.json',protocol)
    if not (B/'lock.json').exists():
        write_frozen(B/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),protocol=sha((D/'protocol.json').read_bytes())))


def confirm():
    spec=read(D/'protocol.json')
    assert sha((D/'protocol.json').read_bytes())==read(B/'lock.json')['protocol']
    assert spec['code']==digest_map() and spec['overlay']=={k:sha(v) for k,v in overlay().items()}


def targets():
    confirm()
    assert sha((E/'rigs.json').read_bytes())==read(D/'protocol.json')['gt_hash']
    rigs=read(E/'rigs.json')
    tasks=[cfg(k.split('-')[0],k,'A',T,rig=rigs[k]['rig']) for k in KEYS]
    with staged(P,overlay()):
        root=jobs(E,'train','x-render',tasks)
    for key in KEYS:
        f=x.read_rgb(root/key/'full.rgb')
        assert len(f)==3 and np.isfinite(f).all()
        display=x.display(torch.from_numpy(f)).numpy()
        for n in (1,3):
            x.deliver(O/'targets'/f'{key}-{n}.rgb',display[:n])
        x.start(O,key,key.split('-')[0],ACQ)


def native():
    confirm()
    tasks=[x.lm_task(O,k,n,'AA',ACQ) for k in KEYS for n in (1,3)]
    with staged(P,overlay()):
        run_jobs(O,'solve','x-lm',tasks)


def al():
    confirm()
    assert torch.cuda.is_available()
    with staged(P,overlay()):
        for s in S:
            def solve():
                for k in KEYS:
                    if k.startswith(s+'-'):
                        for n in (1,3):
                            x.trial(O,k,s,'AL7-'+str(n),ACQ)
            if not all((O/'estimates'/f'{k}-AL7-{n}'/'solution.json').is_file()
                       for k in KEYS if k.startswith(s+'-') for n in (1,3)):
                physics(s,B/('oracle-'+str(time.time_ns())),solve)


if __name__=='__main__' and sys.argv[1] in ('freeze','targets','al','native'):
    configure()
    globals()[sys.argv[1]]()
