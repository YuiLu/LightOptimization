"""Recover one predeclared material/scene block without changing the solver or selecting frames.

Run after the 3-view and 5-view cold reference checks. Original records and previously
sealed returns remain available. Publish the complete replacement block before scoring.
"""
import msvcrt
import subprocess
from e40_solve import *
from e40_seal import seal
from e40_eval import evaluate_shot,participants,variants
from e39_metrics import frame

BLOCK=[k for k in KEYS if k.startswith('alchemist-')]
WORK=W/'repair'
HISTORY=WORK/'before'
BATCH=WORK/'after'
ONLINE=packs('p0')

def within(p):
    if not p.resolve().is_relative_to(W.resolve()) or not W.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(p)
    for item in [p,*p.parents]:
        if item==W.parent: break
        if item.exists() and (os.lstat(item).st_file_attributes & 0x400): raise ValueError(item)

def swap(old,new):
    # Idempotent even if interrupted between these two same-volume renames.
    backup=HISTORY/old.relative_to(W)
    for p in (old,new,backup): within(p)
    if not backup.exists():
        assert old.exists() and new.exists()
        backup.parent.mkdir(parents=True,exist_ok=True)
        old.rename(backup)
    if not old.exists():
        assert new.exists()
        new.rename(old)
    assert old.exists() and backup.exists() and not new.exists()

def stage(name,action):
    done=WORK/(name+'.complete.json')
    if done.exists(): return
    save(W/'status.json',dict(pid=os.getpid(),stage='repair',part=name,status='running',utc=now()),False)
    print(now(),name,flush=True)
    action()
    save(done,dict(utc=now(),stage=name))

def relative(a,b):
    return float(np.linalg.norm(a.astype(float)-b)/np.linalg.norm(b.astype(float)))

def plan():
    confirm()
    assert len(BLOCK)==4 and not (D/'gates-p0.json').exists()
    earlier=read(D/'seal-p0.json')
    assert earlier['sha256']==digest(ONLINE/'sealed.json')
    save(WORK/'original-seal.json',earlier)
    init=read(ONLINE/'inputs.json')
    difference=[]
    for k in BLOCK:
        case=k+'-C'
        raw=W/'three'/case/case
        independent=W/'references'/k/k
        for d in (raw,independent):
            assert stable(d)==0 and digest(d/'receivers.txt')==digest(acq('C')/'alchemist-0'/'receivers.txt')
        y=x.read_rgb(raw/'full.rgb')
        assert np.array_equal(y,x.read_rgb(independent/'full.rgb')[:3])
        target=x.display(torch.from_numpy(y)).numpy()
        prev=x.read_rgb(ONLINE/'targets'/(case+'-3.rgb'))
        assert np.array_equal(prev[0],target[0])
        abc=x.read_rgb(E/'targets'/case/'full.rgb')
        oldref=x.read_rgb(E/'p0-C'/k/'full.rgb')
        ids=x.geometries('alchemist',T)
        for v,t in enumerate(T):
            i=ids[v]['ids']
            diff=target[v,i]-prev[v,i]
            difference.append(dict(key=k,view=t,old_3_vs_old_5=relative(abc[v],oldref[v]),
                old_3_vs_cold_3=relative(abc[v],y[v]),cold_3_vs_cold_5=0.,
                changed_display_channels=int(np.count_nonzero(diff)),max_display_gap=float(abs(diff).max()),
                old_sha=sha(abc[v].tobytes()),cold_sha=sha(y[v].tobytes())))
        init[case]['target']=x.deliver(BATCH/'targets'/(case+'-3.rgb'),target)
    save(BATCH/'inputs.json',init)
    out('reference-recheck.csv',difference)
    tasks=[t for t in read(ONLINE/'solve.json')['tasks'] if t['case_id'][:-4] in BLOCK and t['x_material']=='C']
    assert len(tasks)==8
    for task in tasks: task['target_hash']=init[task['case_id'][:-2]]['target']
    if not (WORK/'plan.json').exists():
        save(WORK/'plan.json',dict(utc=now(),reason='Cold 3-view and 5-view references are identical. In-batch C targets in Alchemist differ at sampled T1 or T2 channels. Replace ALL four targets and all eight C/C runs before any new scoring. Keep V0 starts, all parameters, GT, budget and thresholds locked.',
          original=earlier,protocol=digest(D/'protocol.json'),tasks=[t['id'] for t in tasks],
          train=digest(BATCH/'inputs.json'),file=digest(D/'reference-recheck.csv'),
          deployment='Cold editor per Alchemist C reference and return, plus the A and D deployments of the eight C/C returns.'))
    save(BATCH/'tasks.json',tasks)

def recalibrate():
    tasks=read(BATCH/'tasks.json')
    assert digest(BATCH/'inputs.json')==read(WORK/'plan.json')['train']
    with staged(P,overlay()):
        for j,t in enumerate(tasks):
            run_jobs(BATCH,'arm'+str(j),'x-lm',[t])
    audits={}
    for j in range(0,8,2):
        pair={tasks[i]['method']:BATCH/('arm'+str(i))/tasks[i]['id'] for i in (j,j+1)}
        audits[tasks[j]['case_id']]=paired_checks(pair['C3'],pair['H1'])
    save(WORK/'pair-check.json',audits)

def reseal():
    tasks=read(BATCH/'tasks.json')
    for j,t in enumerate(tasks):
        swap(ONLINE/'solve'/t['id'],BATCH/('arm'+str(j))/t['id'])
    for k in BLOCK:
        case=k+'-C'
        swap(E/'targets'/case,W/'three'/case/case)
        f=case+'-3.rgb'
        swap(ONLINE/'targets'/f,BATCH/'targets'/f)
    swap(ONLINE/'inputs.json',BATCH/'inputs.json')
    old=ONLINE/'sealed.json'
    previous=HISTORY/'online/p0/sealed.json'
    if not previous.exists():
        within(old)
        within(previous)
        old.rename(previous)
    marker=D/'seal-p0.json'
    if marker.exists() and digest(previous)==read(marker)['sha256']:
        assert not (D/'seal-p0-original.json').exists()
        marker.rename(D/'seal-p0-original.json')
    seal('p0')
    before={r['id']:r for r in read(previous)['results']}
    after=read(old)['results']
    retained=[r for r in after if r['id'] not in read(WORK/'plan.json')['tasks']]
    assert len(retained)==52 and all(r==before[r['id']] for r in retained)
    print('Retained 52 original returns without any change',flush=True)

def jobs_for_redeployment():
    items,truth=participants('p0')
    for k in BLOCK: yield 'C',k,k,truth[k]['rig']
    for r in items:
        if r['key'] in BLOCK:
            for m in variants(r):
                if m=='C' or r['fit']=='C':
                    yield m,r['id'],r['key'],r['rig']

def deploy():
    tasks=list(jobs_for_redeployment())
    assert len(tasks)==44,len(tasks)
    receipt=[]
    with staged(P,overlay()):
        for m,ident,k,rig in tasks:
            views=T+H if m in 'AC' else H
            task=host.cfg('alchemist',ident,m,views,rig=rig,x_edits=m in 'AC')
            d=host.jobs(BATCH/'score',m+'-'+ident,'x-render',[task])/ident
            receipt.append(evaluate_shot(d,m))
            if ident==k:
                assert np.array_equal(frame(d,'full')[:3],frame(E/'targets'/(k+'-C'),'full'))
    save(WORK/'deployment.json',receipt)

def activate():
    for m,ident,k,rig in jobs_for_redeployment():
        swap(E/('p0-'+m)/ident,BATCH/'score'/(m+'-'+ident)/ident)

if __name__=='__main__':
    lock=(W/'worker.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    setup()
    try:
        for act in (plan,recalibrate,reseal,deploy,activate):
            stage(act.__name__,act)
    except BaseException as exc:
        save(W/'status.json',dict(stage='repair',status='failed',error=str(exc),utc=now()),False)
        raise
    finally:
        lock.close()
    raise SystemExit(subprocess.call([sys.executable,'-u','mvp/e40_queue.py']))
