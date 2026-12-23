"""Transform verified per-trial receipts into the development matrix and dependencies."""
import json
from collections import defaultdict
import numpy as np
from blackbox_e38_o_diagnostics import table
from blackbox_e38_o_native import E, B, DOC, load, csv_out, X, pre, W, rows, sha


def pairs(trials):
    data={(r['group'],r['id']):r for r in trials}
    for g,k in data:
        tests=[]
        if g=='A-O0' and k.endswith('N1'):
            for base,test in (('N1','N5'),('N2','N1'),('N4','N2'),('N3','N4')):
                tests.append((g,k[:-2]+base,g,k[:-2]+test,base+' to '+test))
        if g=='B-continuation' and k.endswith('plain'):
            tests.append((g,k,g,k[:-5]+'refit','plain to refit'))
        if g=='C-O0':
            tests.append(('A-O0',k,g,k,'one to three'))
        for g0,k0,g1,k1,pair in tests:
            first,last=data[g0,k0],data[g1,k1]
            for metric,better in (('final_joint',1),('final_max_cm',-1),('final_worst_raw',-1),
                                  ('edit_nrmse',-1),('whole',1)):
                if metric=='whole':
                    a,b=[int(v['final_joint']==v['k']) for v in (first,last)]
                else:
                    a,b=[float(v[metric]) for v in (first,last)]
                yield dict(scene=first['scene'],pair=pair,baseline=k0,baseline_group=g0,trial=k1,trial_group=g1,
                       metric=metric,first=a,last=b,outcome='tie' if a==b else 'win' if better*(b-a)>0 else 'loss',
                       severe_raw=int(b>1.25*a and b-a>.005) if metric=='final_worst_raw' else None)


def compile_native():
    trials=table('paired-trials')
    result=list(pairs(trials))
    csv_out('wins.csv',result)
    groups=defaultdict(list)
    for t in trials:
        g=t['group']
        name=t['id'].split('-')[-1] if g in ('A-O0','A-O1','A-ladder','B-continuation','C-O0') else g
        groups[g,name,t['scene']].append(t)
    counts=[]
    for (g,name,scene),items in sorted(groups.items()):
        counts.append(dict(group=g,condition=name,scene=scene,n=len(items),
            initial=sum(t['initial_joint']==t['k'] for t in items),gained=sum(int(t['gained']) for t in items),
            retained=sum(int(t['retained']) for t in items),ever_lost=sum(int(t['lost_after_pass']) for t in items),
            final=sum(t['final_joint']==t['k'] for t in items),strict=sum(t['final_strict']==t['k'] for t in items),
            raw_median=np.median([float(t['final_worst_raw']) for t in items]),
            edit_median=np.median([float(t['edit_nrmse']) for t in items]) if items[0]['edit_nrmse'] else None))
    csv_out('counts.csv',counts)
    writes=[]
    for t in trials:
        writes.append(dict(group=t['group'],id=t['id'],status=t['status'],criterion='whole rig',
             initial=t['initial_sha256'],mapped=t['actual_first_sha256'],first_rgb=t['first_frame_sha256'],
             target=t['target_sha256'],final=t['final_sha256'],views=t['views'],source='paired-trials.csv'))
    for key in load(E/'selection.json')['blocked']:
        writes.append(dict(group='A-ladder',id=key,status='blocked',criterion='endpoint outside legal domain',
                           source='legality.csv'))
    for row in table('view-pairs'):
        writes.append(dict(group='C-single',id=row['id'],status='reused',source='A-O0'))
    for row in table('parity'):
        writes.append(dict(group='parity-'+row['host'],id=row['case'],status=row['status'],source='parity.csv',
                           criterion=row.get('pair') or row['reference']))
    spot=table('spot-pairs') if (DOC/'spot-pairs.csv').exists() else []
    if spot:
        for item in spot:
            writes.append(dict(group='P1-S',id=item['case'],status='completed_pass' if item['passed']=='True' else 'completed_fail',
                           criterion='common-host first model and trajectory parity',source='spot-pairs.csv'))
        for item in table('spot-runs'):
            writes.append(dict(group='P1-S-'+item['run'],id=item['case'],target=item['full_target_sha'],
                           status='completed_pass' if item['recovery']=='True' else 'completed_fail',
                           criterion='same-type physical recovery',source='spot-runs.csv'))
        for item in table('spot-transfer'):
            writes.append(dict(group='spot-original',id=item['id'],status='completed_pass' if item['exact']=='True' else 'completed_fail',
                           criterion='original full historical target SHA-256',target=item['actual_sha256'],source='spot-transfer.csv'))
    else:
        for ident in ['OR-double-spot-color-live','OR-room-color-48D-live','U-A-35001-B-U0','U-35017-B-U0']:
            writes.append(dict(group='P1-S',id=ident,status='pending',criterion='verify full Spot targets and run paired controls'))
    for t in table('spot-recapture'):
        writes.append(dict(group='spot-input-audit',id=t['id'],status='completed_pass' if t['exact']=='True' else 'completed_fail',
                      criterion='full historical target byte identity',source='spot-recapture.csv',target=t.get('actual_sha256')))
    for ident in ('3433','P2','new-proposal'):
        writes.append(dict(group='isolation' if ident=='3433' else 'promotion',id=ident,status='blocked' if ident=='3433' else
                           'not_triggered',criterion='isolated' if ident=='3433' else 'no qualifying two-scene evidence'))
    for name in X:
        rig=E/'preregister-v2'/name/'rig.json'
        assert (rig.parent/'complete').exists() and len(load(rig)['lamps'])==7
        writes.append(dict(group='X/M',id=name,status='sealed',criterion='evaluator-only',target=sha(rig.read_bytes())))
    model=[dict(id=name,method=arm,status='deferred_by_user',wall_cap_s=300,camera_cap=20000,
           cause='User deferred the general model group including its shared controls',
           tokens=None,fees=None,attempts=None,primary_edit=None)
           for name in X for arm in ('C0','C1','M0','M1','M2','M3')]
    csv_out('model-comparison.csv',model)
    writes.extend(dict(group='P1-M',id=t['id']+'-'+t['method'],status=t['status'],criterion=t['cause']) for t in model)
    for path in ['replication','ablations','paired-90']:
        p=DOC/'autolight'/(path+'.csv')
        if p.exists():
            writes.extend(dict(group=path,id=t['id'],status='out_of_scope' if t.get('target')=='generated' else t['status'],source='autolight/'+path+'.csv')
                          for t in table('autolight/'+path))
    csv_out('manifest-status.csv',writes)
    deployed=[r for r in table('autolight/paired-90') if r.get('opened')=='True']
    valid=[r for r in deployed if r['status']=='measured' and r['legal']=='True']
    gates=dict(default='E31',development_only=True,replication='partial',source='protocol.json',
        point_compatible=True,spot='evaluated' if spot else 'pending',
        spot_pairs=len(spot),spot_exact=sum(t['passed']=='True' for t in spot),
        project_scope='paired Unity comparisons; author scenes and generated targets excluded',
        physical={'promote':False,'N3_passes':sum(r['final'] for r in counts
            if r['condition']=='N3' and r['group']=='A-O0'),'new_N3_mechanism':None},
        design='deferred_by_user',confirmation='not_triggered',X=('evaluated' if len(deployed)==90 else 'blocked'),
        X_arms=len(deployed),X_valid=len(valid),route_winner=None,
        matched_H1_positive_gains=sum(t['model']=='H1' and t['stable']=='True' for t in table('matched-step')),
        matched_C3_positive_gains=sum(t['model']=='C3' and t['stable']=='True' for t in table('matched-step')),
        proposal_swap='not_triggered',
        reason='Both Complex C3 first models accept smaller steps. No A-O0 arm exhausted 300 seconds.',
        current_pairs=4,severe_C=sum(int(r['severe']) for r in table('view-pairs')),
        preregistered=load(DOC/'protocol.json')['gate'])
    (DOC/'gates.json').write_bytes((json.dumps(gates,indent=2)+'\n').encode())


if __name__=='__main__':
    compile_native()
