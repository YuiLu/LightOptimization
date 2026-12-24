"""Repeat a full reference stratum in separate editors with no changes to the sealed inputs."""
from e40_solve import *
from e39_metrics import frame
def run():
    assert not (D/'gates-p0.json').exists()
    source=read(E/'p0-C.json')['tasks']
    tasks=[t for t in source if t['id'] in KEYS and t['id'].startswith('alchemist-')]
    assert len(tasks)==4
    paths=[]
    with staged(P,overlay()):
        for task in tasks:
            k=task['id']
            paths.append(host.jobs(W/'references',k,'x-render',[task])/k)
    errors={}
    for d in paths:
        a=frame(E/'targets'/(d.name+'-C'),'full').astype(float)
        def err(p):return np.linalg.norm(frame(p,'full')[:3]-a)/np.linalg.norm(a)
        old=E/'p0-C'/d.name
        errors[d.name]=[err(old),err(d),stable(d)]
    save(W/'reference.json',errors)
    print(errors)
    # Keep this diagnostic separate. Re-seal the complete block in e40_repair.
    return errors

if __name__=='__main__':
    run()
