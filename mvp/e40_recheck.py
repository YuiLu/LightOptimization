"""Isolate the complete affected scene/material stratum before unblinding."""
from e40_solve import *
from e40_base import *
import msvcrt

def recheck():
    h=(W/'worker.lock').open('a+b')
    h.seek(0)
    msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
    folder=packs('p0')
    assert not (folder/'sealed.json').exists() and not (E/'p0-A').exists()
    confirm()
    setup()
    tasks=[t for t in read(folder/'solve.json')['tasks'] if t['x_material']=='C' and 'alchemist' in t['id']]
    assert len(tasks)==8
    keys=[t['id'] for t in tasks]
    def audit(d):
        m=d/'first-center.csv'
        return dict(initial=m.read_text().splitlines()[1],intensities=(d/'first-columns.csv').read_text().splitlines()[3::4],
                   seconds=charge(d)['total_s'],images=charge(d)['images'],scene=digest(d/'scene.json'),
                   receivers=digest(d/'receivers.txt'),result=digest(d/'result.json'))
    receipts={i:audit(folder/'solve'/i) for i in keys}
    stamp=read(W/'isolation.json')['utc'] if (W/'isolation.json').exists() else now()
    save(W/'isolation.json',dict(utc=stamp,input=receipts,plan=keys,
         reason='Two Alchemist C initial renders and intensity columns differ despite identical center coordinates, receivers and atlas. Relaunch entire Alchemist C block with a fresh editor per arm, identical tasks and order.'))
    isolated=W/'isolated'
    for t in tasks:
        target=t['case_id']+'.rgb'
        put(isolated/'targets'/target,(folder/'targets'/target).read_bytes(),True)
    with staged(P,overlay()):
        for j,t in enumerate(tasks):
            run_jobs(isolated,'arm'+str(j),'x-lm',[t])
    results={}
    for j in range(0,len(tasks),2):
        pair={tasks[i]['method']:isolated/('arm'+str(i))/keys[i] for i in (j,j+1)}
        results[keys[j]]=paired_checks(pair['C3'],pair['H1'])
    save(W/'isolation-check.json',results)
    print('All four pairs passed',flush=True)

if __name__=='__main__': recheck()
