"""Per-lamp, camera, and trajectory diagnostics. Run after the solver has sealed its returns."""
from collections import defaultdict
import json
import numpy as np
from blackbox_e38_o_evaluate import (ROOT,DOC,R,E,B,GROUPS,pre,load,rows,read_frame,csv_out,
    truth_catalog,evaluate,sha,collect,from_scores)
from blackbox_e38_o_inputs import published_arc


def table(name):
    return rows((DOC/(name+'.csv')).read_bytes())


def camera_check():
    ref=ROOT.parent/'LightOptimization/results/e36c/evaluator/C-training-targets-legal/room256-3319'
    arc,_=published_arc('native-receipts.zip')
    prefix='evaluator/C-training-targets-legal/room256-3319/'
    capture=json.loads(arc.read(prefix+'capture.json'))
    assert sha((ref/'pixels.rgb').read_bytes())==capture['frame_hash']
    archive=json.loads(arc.read(prefix+'scene.json'))
    items=[]
    n=pre.CHANNELS*4
    for scene in ('room','complex'):
        path=E/'C-training-legal'/scene
        meta=load(path/'scene.json')
        a=(path/'pixels.rgb').read_bytes()
        b=(E/'B-endpoints'/(scene+'-exact')/'0-0.rgb').read_bytes()[3*n:]
        exact=(E/'matched-step'/(scene+'-exact')/'0-0.rgb').read_bytes()[n:]
        report=load(path/'render.json')
        assert len(a)==len(b)==2*n and sha(a)==report['target_hash']
        assert max(report['repeat_view_raw'])<=1e-5 and max(report['repeat_view_log'])<=1e-10
        for i in range(2):
            frame=a[i*n:(i+1)*n]
            camera=meta['camera_ids'][i]
            assert int(camera['id'])==5+i
            for kind in (['B_exact_mapped','C_exact','E36_C'] if scene=='room' else ['B_exact_mapped','C_exact']):
                source=('B-endpoints' if kind=='B_exact_mapped' else 'matched-step')
                cameras=load(E/source/(scene+'-exact')/'scene.json')['camera_ids']
                old=next(t for t in cameras if t['id']==5+i) if kind!='E36_C' else archive['camera_ids'][i+1]
                other=b[i*n:(i+1)*n] if kind=='B_exact_mapped' else (ref/'pixels.rgb').read_bytes()[(i+1)*n:(i+2)*n]
                if kind=='C_exact':
                    other=exact[i*n:(i+1)*n]
                items.append(dict(scene=scene,view=5+i,reference=kind,matrix_exact=camera==old,
                              same_rig=kind!='B_exact_mapped',
                              **pre.compare(other,frame,other)))
    csv_out('camera-audit.csv',items)
    assert all(r['matrix_exact'] and r['passed'] for r in items if r['same_rig'])
    print('camera checks',[(i['scene'],i['view'],i['reference'],i['matrix_exact'],i['passed']) for i in items])


def singles():
    states=table('direction-probes')
    measurements=table('coupling')
    truth=truth_catalog()
    units=[]
    responses=[]
    for s in ['room','complex']:
        name=s+'-exact'
        metrics=[]
        for i in range(1,8):
            probe=next(r for r in states if r['case']==name and r['probe']==f'{i}-half')
            directory=E/'B-endpoints'/name
            a=read_frame(directory/'0-0.rgb')
            b=read_frame(directory/(probe['option']+'-0.rgb'))
            delta=np.linalg.norm(a-b,axis=-1)
            model=next(r for r in measurements if r['model']=='H1' and r['case']==name and
                       int(r['slot'])==i and r['axis']=='logI')
            metrics.append(dict(scene=s,lamp=i,registered=int(i==dict(room=3,complex=6)[s]),
                           **{'dim_l2_v'+str(v):d for v,d in zip((0,3,4,5,6),delta)},
                           H1_logI=float(model['l2']),orthogonal=float(model['orthogonal_l2']),
                           residual_fraction=float(model['fraction'])))
        for r in metrics:
            for c in ['dim_l2_v0','H1_logI','orthogonal']:
                r[c+'_weakest_first']=1+sum(t[c]<r[c] for t in metrics)
            responses.append(r)
            slot=r['lamp']
            for side in ('minus','plus'):
                ident=f'{s}-single-{slot}-{side}'
                p=B/'B-O0'/ident
                rec=load(p/'result.json')
                gt=truth[rec['case_id']]
                def errors(v):
                    m=evaluate(gt,v)
                    return np.flatnonzero((np.array(m['position_cm'])>5)|(np.array(m['relative_I'])>.05))+1
                value=evaluate(gt,rec['final'])
                failed=errors(rec['final'])
                incumbent=[t for t in rows((p/'scores.csv').read_bytes()) if t['new_incumbent']=='1']
                other=lambda t:[int(a) for a in errors(from_scores(t)) if a!=slot]
                drift=next((t for t in incumbent if other(t)),None)
                draws=rows((p/'draws.csv').read_bytes())
                trials=rows((p/'trust-trials.csv').read_bytes())
                missed=[t['iteration'] for t in trials if float(t['prediction'])>0 and t['actual'] and float(t['actual'])<=0]
                fits={t['probe']:t for t in states if t['case']==ident}
                units.append(dict(id=ident,scene=s,slot=slot,side=side,moved_cm=value['position_cm'][slot-1],
                       moved_rel_I=value['relative_I'][slot-1],moved_pass=int(slot not in failed),
                       other_failed=sum(a!=slot for a in failed),failed_lamps=';'.join(map(str,failed)),
                       first_other_drift_camera=drift['cameras'] if drift else None,
                       first_other_drift_model=sum(t['stage']=='lm_anchor_hard' and int(t['cameras'])<=int(drift['cameras'])
                           for t in draws) if drift else None,first_sign_miss=missed[0] if missed else None,
                       joint=value['match_count'],strict=value['strict_match_count'],
                       gain_restricted=fits['single_fit']['actual_mean'],gain_full=fits['full_fit']['actual_mean'],
                       half_response=fits['half']['residual_change'],models=rec['models'],stop=rec['stop']))
    for t in units:
        subset=[r for r in units if (r['scene'],r['side'])==(t['scene'],t['side'])]
        t['error_largest_first']=1+sum(r['moved_cm']>t['moved_cm'] for r in subset)
    csv_out('single-light.csv',units)
    csv_out('dim-ranking.csv',responses)
    print('whole rig failures',[(r['id'],r['failed_lamps']) for r in units if r['joint']<7])


def parity():
    grouped=[]
    for group,path in [('R',R/'aligned-parity.csv'),('A',DOC/'A-parity.csv'),('C',DOC/'C-parity.csv')]:
        for record in rows(path.read_bytes()):
            grouped.append(dict(host=group,lamp='Point',**record))
    csv_out('parity.csv',grouped)
    csv_out('repeat-audit.csv',rows((pre.WORK/'preflight-evaluator/repeat-audit.csv').read_bytes()))
    csv_out('first-model.csv',rows((pre.WORK/'p0r-aligned-first-model/summary-w4.csv').read_bytes()))
    for n in ('R','A','C'):
        print(n,sum(r['status']=='completed_pass' for r in grouped if r['host']==n))


def history():
    rows0=[]
    recs=collect()
    for (group,name),rec in recs.items():
        p=GROUPS[group]/name
        draws=rows((p/'draws.csv').read_bytes())
        for q in sorted({i['stage'] for i in draws}):
            frames=[i for i in draws if i['stage']==q]
            rows0.append(dict(group=group,id=name,stage=q,images=sum(int(i['group_cameras']) for i in frames),
                render_and_read_s=sum(float(i['group_s']) for i in frames),total_s=rec['total_time']))
        assert sum(int(i['group_cameras']) for i in draws)==rec['total_cameras']
    csv_out('draw-cost.csv',rows0)


if __name__=='__main__':
    singles()
    camera_check()
    parity()
    history()
