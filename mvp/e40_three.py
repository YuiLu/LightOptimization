"""Confirm the reference in independent three-view editor processes."""
from e40_solve import *
from e39_metrics import frame
def run():
    assert not (D/'gates-p0.json').exists()
    tasks=read(E/'targets.json')['tasks']
    with staged(P,overlay()):
        for task in tasks:
            k=task['id']
            if k.startswith('alchemist-') and k.endswith('-C'):
                d=host.jobs(W/'three',k,'x-render',[task])/k
                a=frame(d,'full').astype(float)
                for v in (E/'targets'/k,W/'references'/k[:-2]/k[:-2]):
                    print(k,v.name,np.linalg.norm(a-frame(v,'full')[:3])/np.linalg.norm(a))

if __name__=='__main__':
    run()
