"""Accounting views: formal simulated per-arm charges and measured native job costs stay separate."""
from collections import defaultdict
import re
from e40_base import *

def group(job):
    labels=[
        ('R/cold/','cold'),('R/steps/','step'),('R/dev/','developer_model'),
        ('pool/','pool'),('inspect/','inspection'),('online/acquire-','common_acquisition'),
        ('online/additional/','extra_acquisition'),('online/p0/solve/','primary_native'),
        ('online/p1/solve/','conditional_native'),('physics-','AL7_oracle'),
        ('invalid/','discarded_first'),('repair/before/online/','discarded_isolated'),
        ('repair/before/evaluation/','discarded_renders'),('references/','reference_check'),
        ('evaluation/targets/','target'),('evaluation/p0-','primary_scoring'),
        ('evaluation/p1-','conditional_scoring'),('evaluation/s0-','initial_transfer')]
    return next(k for path,k in labels if job.startswith(path))

def account():
    costs=[]
    groups=defaultdict(list)
    for p in sorted(W.rglob('charge.csv')):
        job=p.parent.relative_to(W).as_posix()
        item=dict(job=job,category=group(job),**rows(p)[0])
        costs.append(item)
        groups[item['category']].append(item)
    out('native-cost.csv',costs)
    out('native-totals.csv',[dict(category=k,jobs=len(q),images=sum(int(i['images']) for i in q),
        **{f:sum(float(x[f]) for x in q) for f in ('total_s','render_s','readback_s')}) for k,q in sorted(groups.items())])
    processes=[];tasks=[]
    for p in sorted(W.rglob('binary-*.json')):
        meta=read(p)
        name=p.relative_to(W).as_posix()
        log=p.parent/meta['log']
        entries=re.findall(r'\[E32-C\] (\S+?) complete in ([.0-9]+)s',log.read_text(encoding='utf-8',errors='replace'))
        tasks.extend(dict(process=name,task=q,logged_s=s) for q,s in entries)
        active=sum(float(s) for _,s in entries)
        processes.append(dict(job=name,wall=meta['wall_seconds'],log=meta['log'],log_sha=digest(log),
            logged_jobs=len(entries),logged_s=active,other_s=meta['wall_seconds']-active,assemblies=encode(meta['assemblies'])))
    out('process-cost.csv',processes)
    out('process-tasks.csv',tasks)
    stages=[read(p) for p in sorted((W/'queue').glob('*.json')) if p.stem!='finish']
    out('stage-cost.csv',sorted(stages,key=lambda q:q['utc']))
