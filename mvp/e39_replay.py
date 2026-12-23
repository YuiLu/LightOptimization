"""Recapture archived E38 returns, never call either optimizer."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
W=ROOT/'tmp/e39-o'
D=ROOT/'docs/blackbox-e39-o'
A=ROOT/'docs/blackbox-e38-o/autolight'
SOURCE='487c4d24a4e60724a4fa84ddca9648b195d4d401'
SPEC='251cd91bb310341c0598653a6cf6549ea1b488110f87aadecc10364dce9d037b'
V=(0,3,4,5,6)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def out(name,values):
    path=D/name
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        fields=list(dict.fromkeys(k for r in values for k in r))
        w=csv.DictWriter(f,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(values)


def archive():
    with zipfile.ZipFile(A/'x-evaluator.zip') as z:
        all_arms=json.loads(z.read('sealed-90.json'))
        assert len(all_arms)==90
        arms=[a for a in all_arms if a['fixed']]
        gt={a['blind_id']:json.loads(z.read('reference/'+a['blind_id']+'.json'))['lamps'] for a in arms}
    assert len(arms)==72 and len(gt)==6
    return arms,gt


def extra(text):
    old='Render(rig,"full");'
    assert text.count(old)==1
    return text.replace(old,old+'''
                if(task.x_edits && task.method!="risk") {
                    var half=(Lamp[])rig.Clone();
                    for(int i=0;i<half.Length;i++) half[i].intensity*=.5f;
                    Render(half,"allhalf");
                }''')


def render():
    from blackbox_e38_o_x_host import overlay,staged,run_jobs,cfg,P,EXP
    from blackbox_e38_o_native import git
    assert git('show',SOURCE+':docs/blackbox-e38-o/autolight/x-evaluator.zip')==(A/'x-evaluator.zip').read_bytes()
    arms,gt=archive()
    jobs={}
    for a in arms:
        mat=a['condition'][-1]
        s=a['scene']
        for name,rig in [(a['id'],a['rig']),(a['blind_id']+'-ref-'+mat,gt[a['blind_id']])]:
            jobs[name]=cfg(s,name,mat,V,rig=rig,x_edits=True)
    # Independent second process for same-GPU noise, including nonzero differences.
    repeat=[jobs[x] for x in ('room-x2-ref-A','complex-x3-ref-A','room-x2-AL7-1-AA','complex-x3-O7-1-BA')]
    src=overlay()
    assert read(A/'x-lock.json')['overlays']=={k:sha(v) for k,v in src.items()}
    src[EXP]=extra(src[EXP].decode()).encode()
    with staged(P,src):
        run_jobs(W/'R','frames','x-render',list(jobs.values()))
        run_jobs(W/'R','repeat','x-render',repeat)


if __name__=='__main__':
    render()
