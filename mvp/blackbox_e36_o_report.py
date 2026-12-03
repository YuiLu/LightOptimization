"""Build and verify the compact E36-O public report from native receipts."""
import argparse
import hashlib
import zipfile
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from blackbox_e26 import read, rows
from blackbox_e29 import sha
from blackbox_e29_report import decode_target
from blackbox_e30 import freeze
from blackbox_e32_o_report import verify_native
from blackbox_e33_o_report import rig_stats
from blackbox_e34_o_report import frozen_mask
from blackbox_e35_o_diagnostics import vector
from blackbox_e35_o_report import clipping, f64, metrics, physical_matching, table
from blackbox_e36_o import BASE, E35, HOME, ROOT, STAGES, evidence_index, historical_arm, pinned_file
from blackbox_e36_o_diagnostics import margin

DEST=ROOT/'docs/blackbox-e36-o'
ONLINE={'U','S4','T-online','U-replicate','U-radius'}
RAW={'result.json','frozen-render-inputs.json','scene.json','target.csv','branch-trace.csv','budget-queries.csv',
     'budget-candidates.csv','query-log.csv','checkpoints.csv','termination-trials.csv','layout-audit.csv','profiling.csv',
     'e33-unfreeze.csv','e32-target-repeat.csv','e32-initial-errors.csv','observation-cameras.csv','view-metrics.csv',
     'physical-motion.csv','chart-updates.csv','render-warmup.csv'}


def text_sha(path):
    # Git can check out the report with CRLF or LF; native payloads and archived bytes remain exact.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def archive(dest,groups):
    members={}; records={}
    for name,entries in sorted(groups.items()):
        path=dest/name
        with zipfile.ZipFile(path,'w') as z:
            for key,f in sorted(entries.items()):
                data=f.read_bytes()
                z.writestr(zipfile.ZipInfo(key),data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
                members[key]=dict(archive=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        records[name]=dict(bytes=path.stat().st_size,sha256=sha(path))
        if records[name]['bytes']>95_000_000: raise ValueError(f"Archive exceeds evidence size limit: {name}")
    return dict(members=members,archives=records)


def sources(out):
    data={read(p)['code']:read(p) for p in out.glob('source-e36-*.json')}
    assert len(data)>=2
    return data


def validate_trace(a,c,r,p,tr):
    base=vector(tr[0]['theta']); dims=len(rows(p/'layout-audit.csv'))
    lay=rows(p/'layout-audit.csv'); prev=np.zeros(dims,dtype=bool); seen=[]; counts=Counter()
    for z in tr:
        mask=np.array([x=='1' for x in z['mask'].split(';')]); new=np.array([x=='1' for x in z['new_axis_mask'].split(';')]);
        x=vector(z['theta']); free=frozen_mask(lay,c,mask,x)
        if z['event']!='stop' and f64([base[i] for i in free])!=f64([x[i] for i in free]):
            raise ValueError(f"Inactive packed binary64 changed: {p.name}/{z['event']}")
        if len(mask)!=dims or np.any(prev & ~mask) or np.any(new & ~mask):
            raise ValueError(f"Invalid schedule mask: {p.name}")
        if np.any(mask&~prev) and z['event']!='start':
            if not np.all(new[mask&~prev]): raise ValueError(f"Missing newly released axes: {p.name}")
        prev=mask
        if not seen or seen[-1]!=z['groups']: seen.append(z['groups'])
        if z['event']=='model': counts[z['groups']]+=1
    schedule=STAGES[a.get('e33Unlock',0)]
    if tuple(seen)!=schedule[:len(seen)] or dims not in (16,48): raise ValueError(f"Stage/layout drift: {p.name}/{seen}")
    limit=3 if a.get('e33Unlock')==1 else 2
    if any(counts[x]>limit for x in schedule[:-1]): raise ValueError(f"Completed model cap: {p.name}")
    for z in tr:
        if z['event']=='model' and z['groups']!=schedule[-1] and float(z['seconds'])>75:
            # Capture can cross 75s inside a Jacobian; no pre-full model may start after it.
            earlier=[q for q in rows(p/'budget-queries.csv') if int(q['total_images']) < int(z['images']) and q['phase']=='anchor']
            if earlier and float(earlier[-1]['start_s'])>75.05: raise ValueError(f"Late pre-full model: {p.name}")
    return seen,counts


def compact_pose(c,r,scene,eligible):
    def pmat(x): return physical_matching(c,x,scene)['same_type_full_pass']
    first=next((q for q in eligible if pmat(vector(q['theta']))),None)
    first_inc=next((q for q in eligible if q['incumbent']=='1' and pmat(vector(q['theta']))),None)
    return dict(physical_pass=pmat(r['final']),matched_first_pass_s=float(first['completed_s']) if first else None,
                matched_first_pass_images=int(first['images']) if first else None,
                matched_first_incumbent_s=float(first_inc['completed_s']) if first_inc else None,
                matched_first_incumbent_images=int(first_inc['images']) if first_inc else None)


def checkpoints(out,cameras):
    by=defaultdict(list)
    for z in cameras: by[z['arm'],z['pose_id']].append(z)
    records=[]
    for path in sorted(out.glob('checkpoints-*-plan.json')):
        for z in read(path):
            v=by[z['eval_arm'],z['pose_id']]
            one={int(q['view']):q for q in v if q['repeat']=='0'}
            if set(one)!={0,1,2,5,6} or len(v)!=5: raise ValueError(f"Wrong offline camera split: {z}")
            item=dict(z)
            for label,views in [('train',(0,1,2)),('held',(5,6))]:
                for key in ('raw','log','display'):
                    item[f'{label}_{key}']=math.sqrt(sum(float(one[i][key])**2 for i in views)/len(views))
            records.append(item)
    return records


def verify_pairing(main,poses):
    by=defaultdict(list)
    for z in main: by[z['seed'],z['distribution']].append(z)
    for (seed,dist),g in by.items():
        assert len(g)==4 and {r['variant'] for r in g}=={'U0','U1','U4','U5'}
        for k in ('target_sha256','native_initial_sha256','native_truth_sha256','source_sha256','dim'):
            if len({r[k] for r in g})!=1: raise ValueError(f"Unpaired inputs: {seed}/{dist}/{k}")
        ga,gb=(by.get((seed,kind),[]) for kind in 'AB')
        if ga and gb and ga[0]['native_truth_sha256']!=gb[0]['native_truth_sha256']:
            raise ValueError(f"A/B native truth drift: {seed}")
        a,b=(poses[f'{seed}-{d}'] for d in 'AB')
        if f64(a['initial'][42:])!=f64(b['initial'][42:]) or a['initial'][:42]!=a['truth'][:42]:
            raise ValueError(f"A/B directional mismatch: {seed}")


def select_results(out):
    cases={}; arms={}
    for f in sorted(out.glob('realized-*.json')):
        reg=read(f)
        for a in reg['arms']:
            receipt=out/f"arms/{a['id']}/result.json"
            if receipt.is_file() and read(receipt).get('sourceSha256')!=reg['code']:
                continue  # a superseded diagnostic registration is retained for provenance
            if a['id'] in arms: raise ValueError(f"Duplicate accepted arm registration: {a['id']}")
            arms[a['id']]=dict(a,code=reg['code'])
            cases[a['case']]=reg['cases'][a['case']]
    return cases,arms


def c2_effect(out):
    results=[]
    for kind in ('spot','mixed'):
        p=out/f'arms/C2-{kind}'
        tab={z['variant']:z for z in rows(p/'e36-correction-compare.csv')}
        current=dict(state=kind,status='not_comparable',outperforms=False)
        if set(tab)=={'C0','C1','C2'} and all(z['status']=='legal' for z in tab.values()):
            if len({int(z['images']) for z in tab.values()})!=1: raise ValueError("Unequal C2 query costs")
            direct=min((tab['C0'],tab['C1']),key=lambda z:float(z['F']))
            c2=tab['C2']
            reps,design=(vector(direct['repeat_F']),direct['variant']) if float(direct['F'])<=float(c2['shared_best_F']) else (vector(c2['shared_best_repeat_F']),'C1_shared_scan')
            gain,lim,noise=margin(reps,vector(c2['repeat_F']),[float(c2['F0'])]*3)
            novel=c2['theta'] not in {tab['C0']['theta'],tab['C1']['theta'],c2['shared_best_theta']}
            lower=float(c2['error_corrected'])<float(c2['error_baseline'])
            current.update(status='paired',margin=gain,threshold=lim,baseline=design,noise=noise,novel=novel,
                           corrects_prediction=lower,outperforms=gain>lim and novel and lower)
        results.append(current)
    return dict(status='meets_fixed_state_gate' if all(z['outperforms'] for z in results) else 'not_met',states=results)


def build(out,dest):
    dest.mkdir(parents=True,exist_ok=True)
    d=read(out/'manifest-design.json'); fixed=read(out/'frozen-starts.json')
    src=sources(out); cases,arms=select_results(out)
    status=[]; timing=[]; all_metrics=[]; trace=[]; clip=[]; lamps=[]; files=defaultdict(dict); tabs=defaultdict(list)
    target_map={}; input_proofs={}
    for ident,a in arms.items():
        p=out/'arms'/ident; c=cases[a['case']]; r=read(p/'result.json'); stage=a['stage']
        if r['status']!='completed' or r['sourceSha256']!=a['code'] or a['code'] not in src:
            raise ValueError(f"Unusable result: {ident}/{r['status']}")
        key=c['e28Target']; meta=read(out/f'targets/{key}.json')
        if r['targetSha256']!=meta['hash']: raise ValueError(f"Wrong target: {ident}")
        if key not in target_map:
            rels=[f'targets/{key}.json',f'targets/{key}.rgb',f'observations/{key}.rgb',f'observations/{key}.sha256']
            target_map[key]=dict(base=BASE,archive_ref='docs/blackbox-e35-o/evidence-index.json',target_sha256=meta['hash'],
                                 files={i:pinned_file(E35,i,out/i) for i in rels})
        scene=read(p/'scene.json'); layout=rows(p/'layout-audit.csv')
        if (scene['unity'],scene['urp'],scene['graphics'],scene['colorSpace'])!=('2022.3.62f3c1','14.0.12','Direct3D11','Linear'):
            raise ValueError(f"Unexpected native renderer: {ident}")
        obs=rows(p/'observation-cameras.csv'); camera_pins={z['view']:z['target_sha256'] for z in obs}
        if set(camera_pins)!={str(i) for i in range(7)}: raise ValueError(f"Wrong camera receipt: {ident}")
        if 'camera_targets' in target_map[key] and target_map[key]['camera_targets']!=camera_pins:
            raise ValueError(f"Target frames drifted: {ident}")
        target_map[key]['camera_targets']=camera_pins
        inp=read(p/'frozen-render-inputs.json')
        input_proofs[ident]=dict(scene=c['scene'],scene_sha256=src[a['code']]['scenes'][c['scene']],source_sha256=a['code'],
                                 target_sha256=r['targetSha256'],initial_float64_sha256=inp['initialFloat64Sha256'],truth_float64_sha256=inp['truthFloat64Sha256'])
        s=dict(arm=ident,stage=stage,status='completed_diagnostic',stop=r['stop'],source_sha256=r['sourceSha256'],target_sha256=r['targetSha256'])
        for f in p.iterdir():
            if f.is_file() and (f.name in RAW or f.name.startswith(('e36-','e35-round-','e35-unlock-'))):
                files['native-online.zip' if stage in ONLINE else 'native-diagnostics.zip'][f'arms/{ident}/{f.name}']=f
            if f.suffix=='.csv' and f.name.startswith(('e36-','e35-round-','e35-unlock-')):
                tabs[f.name]+=rows(f)
        if stage in ONLINE:
            m,tr,pl,t,_,eligible=metrics(a,c,r,p,meta)
            seen,counts=validate_trace(a,c,r,p,tr)
            m.update(compact_pose(c,r,scene,eligible),stages=';'.join(seen))
            m['phase_models']=';'.join(f'{k}:{v}' for k,v in counts.items())
            m['jacobian']='JD' if a.get('e35Columns')=='JD' else 'J0'
            m['source_variant']=m['source_sha256']
            all_metrics.append(m); trace+=tr; clip+=clipping(p,tr); lamps+=pl; timing.append(t)
            s.update(status='completed_pass' if m['physical_pass'] else 'completed_fail',images=m['images'],seconds=m['seconds'],models=r['models'])
        else:
            timing.append(dict(arm=ident,stage=stage,mode='fixed_state',wall_s=r['seconds'],diagnostic_s=r['optimizationSeconds'],
                               audit_images=r['auditCameras'],held_evaluation_images=r['acceptanceCameras'],models=r['models'],stop=r['stop']))
        status.append(s)
    main=[r for r in all_metrics if r['stage']=='U']
    if {r['arm'] for r in main}!={a['id'] for a in d['U']}: raise ValueError("Incomplete new U matrix")
    verify_pairing(main,fixed)
    parity=tabs['e35-unlock-parity.csv']
    if len(parity)!=12 or any(z['packed_f64_frozen']!='1' or z['native_frozen']!='1' for z in parity):
        raise ValueError("Missing staged native parity")
    cam=tabs['e36-checkpoint-views.csv']
    for z in cam:
        c=cases[arms[z['arm']]['case']]
        if z['target_sha256']!=target_map[c['e28Target']]['camera_targets'][z['view']]: raise ValueError("Drift in checkpoint target")
    cp=checkpoints(out,cam)
    hist=[]; hp={}
    for seed in (35001,35009):
        for dist in 'AB':
            for u in (0,1,4):
                tag=f'U-B-{seed}-{dist}-U{u}'
                p,r,c,proof=historical_arm(tag); meta=read(out/f'targets/{c["e28Target"]}.json')
                a=dict(id=tag,policy='e33-unlock',stage='E35-historical',e33Unlock=u,method='C3',cap=1_000_000)
                e,_=verify_native(a,c,r,p); q,*_=metrics(a,c,r,p,meta)
                q.update(compact_pose(c,r,read(p/'scene.json'),e),jacobian='J0')
                hist.append(q); hp[tag]=proof
    g=dict(S3=read(out/'gate-s3.json'),T=read(out/'gate-t.json'),C=read(out/'gate-c.json'),secondary=read(out/'gate-u-secondary.json'))
    g['JD_online']=read(out/'gate-s4.json') if g['S3']['status']=='triggered' else dict(status='not_triggered',reason='S3 requires ≥2/3 wins')
    g['C2_fixed']=c2_effect(out) if g['C']['status']=='triggered' else dict(status='not_triggered',reason='Both states must have a stable direction')
    g['C2_online']=dict(status='not_authorized')
    g['C']['stable_pairs']=[]
    for z in tabs['e36-scale-sweep.csv']:
        if z['arm'] in {'C-spot','C-mixed'} and z['status']=='stable_pair':
            g['C']['stable_pairs'].append(dict(arm=z['arm'],direction=z['direction'],smaller_h=float(z['h']),
              smaller_scale=float(z['scale']),cosine=float(z['adjacent_cos']),change_ratio=float(z['adjacent_change_ratio'])))
    for part,status_key,expected_count in (('S4',g['S3']['status'],4),('T-online','triggered' if any(z['verified_descent'] for z in g['T']) else 'not_triggered',sum(z['verified_descent'] for z in g['T'])),
          ('C2',g['C']['status'],2),('U-replicate',g['secondary']['replication']['status'],8),('U-radius',g['secondary']['radius']['status'],2)):
        n=sum(s['stage']==part for s in status)
        if status_key=='triggered' and n!=expected_count or status_key!='triggered' and n!=0:
            raise ValueError(f"Conditional count disagrees with gate: {part}/{n}")
        if status_key!='triggered': status.append(dict(arm=part,stage=part,status='not_triggered',stop='gate_not_met'))
    status.append(dict(arm='C2-online',stage='C2-online',status='not_authorized',stop='separate_approval_required'))
    jd=[r for r in all_metrics if r['stage']=='S4']
    by={z['arm']:z for z in main}
    interaction=[]
    for j in jd:
        r=by['U-'+j['arm'].removeprefix('S4-').removesuffix('-JD')]
        vals={k:j[k]-r[k] for k in ('final_held_raw','final_train_raw','seconds','images')}
        interaction.append(dict(JD=j['arm'],J0=r['arm'],JD_full_pass=j['physical_pass'],J0_full_pass=r['physical_pass'],**{k+'_delta':v for k,v in vals.items()}))
    radius=[]
    for z in (j for j in all_metrics if j['stage']=='U-radius'):
        control=by[z['arm'].removesuffix('-current')]
        radius.append(dict(control=control['arm'],live_radius=z['arm'],reset_full_pass=control['physical_pass'],live_full_pass=z['physical_pass'],
                           reset_F=control['final_F'],live_F=z['final_F'],reset_held_raw=control['final_held_raw'],live_held_raw=z['final_held_raw'],
                           reset_images=control['images'],live_images=z['images'],reset_seconds=control['seconds'],live_seconds=z['seconds']))
    rescue=[]
    for j in (r for r in all_metrics if r['stage']=='T-online'):
        p=out/'arms'/j['arm']; q=[z for z in rows(p/'branch-trace.csv') if z['source']=='rescue']
        if len(q)!=1: raise ValueError("Rescue did not use exactly one trial under native acceptance")
        rescue.append(dict(origin=j['arm'],**q[0],final_F=j['final_F'],physical_pass=j['physical_pass'],held_raw=j['final_held_raw']))
    freeze(dest/'manifest.json',dict(protocol=d,arms=list(arms.values()),cases=cases,secondary_design=read(out/'secondary-design.json'),historical_parent=BASE))
    freeze(dest/'frozen-protocol.json',dict(baseline=BASE,source_receipts=src,targets=target_map,inputs=input_proofs,
                 design=d,initial_states=fixed,archived_historical_ledger_sha256=hp,terminal=read(out/'stall-inputs.json')))
    freeze(dest/'gates.json',g)
    table(dest/'manifest-status.csv',status)
    table(dest/'u5-generalization.csv',all_metrics+hist)
    table(dest/'unlock-trace.csv',trace)
    table(dest/'unlock-trial-clip.csv',clip)
    table(dest/'physical-errors.csv',lamps)
    table(dest/'unlock-parity.csv',parity)
    table(dest/'round-trip.csv',tabs['e35-round-trip.csv'])
    table(dest/'jd-fixed-state.csv',tabs['e36-jd-fixed.csv'])
    table(dest/'jd-proposals.csv',tabs['e36-jd-proposals.csv'])
    if interaction: table(dest/'jd-u4-interaction.csv',interaction)
    if radius: table(dest/'radius-ablation.csv',radius)
    table(dest/'stall-orthogonal-probes.csv',tabs['e36-stall-probes.csv'])
    if rescue: table(dest/'stall-rescue-trials.csv',rescue)
    table(dest/'correction-scale-sweep.csv',tabs['e36-scale-sweep.csv'])
    table(dest/'correction-parity.csv',tabs['e36-correction-parity.csv'])
    if tabs['e36-correction-compare.csv']: table(dest/'correction-candidates.csv',tabs['e36-correction-compare.csv'])
    table(dest/'timing.csv',timing)
    table(dest/'checkpoints.csv',cp)
    for receipt in src.values():
        rev=receipt['revision']; overlay=out/f'source-overlay-{rev}.zip'
        # E36 U1 ran before the overlay archival hook; the three worktree sources still match its immutable receipt.
        if not overlay.exists():
            with zipfile.ZipFile(overlay,'w',zipfile.ZIP_DEFLATED) as z:
                for rel in receipt['changed_files']:
                    f=ROOT/'Light'/rel
                    if sha(f)!=receipt['source'][rel]: raise ValueError(f"No exact U source available: {rel}")
                    z.write(f,rel)
        with zipfile.ZipFile(overlay) as z:
            if set(z.namelist())!=set(receipt['changed_files']) or any(
                    hashlib.sha256(z.read(rel)).hexdigest()!=receipt['source'][rel] for rel in z.namelist()):
                raise ValueError(f"Runtime overlay hash mismatch: {rev}")
        files['native-source.zip'][overlay.name]=overlay
        receipt_path=out/f'source-{rev}.json'; files['native-source.zip'][receipt_path.name]=receipt_path
    for p in (out/'rejected').glob('*/*'):
        if p.is_file() and p.name in {'result.json','e36-stall-model.csv'}:
            files['native-diagnostics.zip'][p.relative_to(out).as_posix()]=p
    for p in out.glob('process-*.json'):
        files['native-diagnostics.zip'][p.name]=p
    for p in (out/'targets/fixtures').glob('**/*.csv'):
        files['native-diagnostics.zip'][p.relative_to(out).as_posix()]=p
    write_report(dest,d,main,all_metrics,hist,timing,g,rescue,interaction,cp,radius,(out/'rejected').is_dir())
    idx=archive(dest,files); idx['inherited_targets']=target_map
    idx['files']={p.name:text_sha(p) for p in sorted(dest.iterdir()) if p.suffix in ('.csv','.json','.md') and p.name!='evidence-index.json'}
    freeze(dest/'evidence-index.json',idx)
    verify_public(dest)


def write_report(dest,d,main,m,hist,timing,g,rescue,interaction,cp,radius,has_rejected):
    totals={v:[sum(z['physical_pass'] for z in main if z['variant']==v and z['distribution']==dist) for dist in 'AB'] for v in ('U0','U1','U4','U5')}
    count=Counter(z['stage'] for z in m)
    winner4=totals['U4']
    note=('在本轮仅方向扰动中复现，在联合扰动中未复现；证据限于方向主导条件。' if winner4[0]>0 and winner4[1]==0 else
          '仅方向与联合扰动均出现完整恢复。' if all(winner4) else '本轮没有复现完整物理恢复。' if not any(winner4) else '仅在联合扰动中观察到完整恢复。')
    md=['# E36-O：解锁顺序、Hard 阴影方向列和 LM 停滞探测','',
        f'主矩阵 **16/16**。方向优先 U4：{winner4[0]}/2 A、{winner4[1]}/2 B；位置优先 U5：{totals["U5"][0]}/2 A、{totals["U5"][1]}/2 B。U4 {note}',
        '', '## 冻结设计', '',
        '沿用 E35 GT-B（4 Point + 3 Spot，48 个自由度）、Unity 2022.3.62f3c1 / URP 14.0.12，D3D11。优化目标为 V0–V2 的 Hard 线性 HDR RGB / Signed Log；V5–V6 独立留出。两类初值共享同 seed 的 20° Spot 旋转；B 额外叠加 10/20 cm、0.25/0.35 log 强度、0.20/0.30 log 色比。锥角固定，原 Collider、rho 和 trust 更新不变。',
        '', '完整恢复采用同类型一对一匹配：位置 ≤5 cm、Spot 方向和锥角 ≤3°、强度与色度误差 ≤5%。截止后返回的查询仅计费，不能成为 incumbent。每个在线臂至多 300 秒；固定诊断和留出复拍另计。', '',
        '## U：哪种初值适合分阶段解锁？','',
        'U0 开放全量；U1 先开放位置与方向；U4 先开方向；U5 先开位置。U4/U5 都限制每个预开放阶段最多两个完整模型，75 秒时在下一个模型边界全部开放。原生固定状态通过 12/12 个阶段校验，冻结参数逐位一致。','',
        '| Schedule | A：仅方向 | B：联合 | E35 历史 A / B |','|---|---:|---:|---:|']
    for u in ('U0','U1','U4','U5'):
        h=[sum(z['physical_pass'] for z in hist if z['variant']==u and z['distribution']==dist) for dist in 'AB']
        md.append(f'| {u} | {totals[u][0]}/2 | {totals[u][1]}/2 | '+(f'{h[0]}/2、{h[1]}/2' if u!='U5' else '—')+' |')
    md+=['','| 新状态 | 臂 | 完整恢复 | 首次通过 / 首次 incumbent（秒） | 训练 Raw / 留出 Raw | 留出 Log / Display | 用时 / 图数 |',
         '|---|---|---:|---:|---:|---:|---:|']
    def val(x,fmt='.3g'): return '—' if x is None else format(x,fmt)
    for z in main:
        m0,m1=val(z['matched_first_pass_s']),val(z['matched_first_incumbent_s'])
        md.append(f'| {z["seed"]}-{z["distribution"]} | {z["variant"]} | {"✓" if z["physical_pass"] else "—"} | {m0} / {m1} | {z["final_train_raw"]:.4g} / {z["final_held_raw"]:.4g} | {z["final_held_log"]:.4g} / {z["final_held_display"]:.4g} | {z["seconds"]:.1f}s / {z["images"]:,} |')
    gained = g['secondary']['replication']['new_B']
    harmed = g['secondary']['replication']['A_held_regression']
    pairs={(z['seed'],z['distribution'],z['variant']):z for z in main}
    if gained:
        for seed in gained:
            z=pairs[seed,'B','U5']
            md+=['',f'{seed}-B：U5 在 {z["matched_first_incumbent_s"]:.2f} 秒首次成为完整恢复 incumbent；同初值 U0/U1 未恢复。']
    if harmed:
        for seed in harmed:
            v=[pairs[seed,'A',u]['final_held_raw'] for u in ('U0','U1','U5')]
            md+=['',f'{seed}-A：U5 的留出 Raw 为 {v[2]:.4f}，U0/U1 为 {v[0]:.4f}/{v[1]:.4f}；超过预注册的留出质量门槛。']
    md+=['',f'[匹配预算复拍](checkpoints.csv)提供 {len(cp)} 个 incumbent 条目，分别按共同经过时间、共同训练图数和 300 秒结果保持比较，含训练及留出 Raw / Log / Display。定位、角度、亮度和色度最大误差见 [物理误差](physical-errors.csv)。',
         '',f'U5 独立 seed 复验：`{g["secondary"]["replication"]["status"]}`；受 reset 影响的半径消融：`{g["secondary"]["radius"]["status"]}`。',
         '', '## S：Hard Spot 方向列是否有效？' ,'',
         '固定状态只替换六根 Spot 方向列；Hard 中心、stencil、物理步长和其他列保持一致。每套候选试 1、1/2、1/4，每个不同端点三次 native 复拍。','',
         '| 状态 | JD 相对 J0 的最优重复优势 | 3× 噪声及数值门槛 | 通过 |','|---|---:|---:|---:|']
    if radius:
        at=md.index('## S：Hard Spot 方向列是否有效？')
        outcomes=[f'- {z["control"]}：沿用当前半径后完整恢复：{"通过" if z["live_full_pass"] else "未达标"}；留出 Raw {z["reset_held_raw"]:.4g} → {z["live_held_raw"]:.4g}。' for z in radius]
        md[at:at]=['半径消融仅改变新轴沿用当前半径或恢复初始半径，两个对照：','',*outcomes,'']
    for z in g['S3']['states']:
        md.append(f'| {z["state"]} | {val(z.get("margin"))} | {val(z.get("threshold"))} | {"✓" if z["jd_win"] else "—"} |')
    md+=['',f'固定状态胜出 **{sum(z["jd_win"] for z in g["S3"]["states"])}/3**，JD × U4 在线交互：`{g["JD_online"]["status"]}`。']
    if interaction:
        j=g['JD_online']
        lost_u0=sum(r['J0_full_pass'] and not r['JD_full_pass'] for r in interaction if '-U0-' in r['JD'])
        md+=['',f'在线新增 {j["new_recovery"]} 次完整恢复；U4 丢失 {j["lost_recovery"]} 次，U0 丢失 {lost_u0} 次。留出 Raw 非退化门槛：{"通过" if j["held_ok"] else "未通过"}。详细对比见 [交互表](jd-u4-interaction.csv)。']
    md+=['','## T：被拒的 LM 方向之外是否仍有下降？','',
         '两个真实末端中心各审计四个组块方向和两个按信赖半径/阻尼归一化的 LM 正交方向，每方向正负两侧、0.5/1.0 比例。只用训练 Hard 结果选端点，独立留出另行验证。','',
         '| 中心 | 可行探测/24 | 最佳候选 | 保守复拍下降 | 门槛 | 救援触发 |','|---|---:|---|---:|---:|---:|']
    for z in g['T']:
        md.append(f'| {z["origin"]} | {z["legal_probes"]}/24 | {z.get("kind","—")} | {val(z.get("margin"))} | {val(z.get("threshold"))} | {"✓" if z["verified_descent"] else "—"} |')
    if has_rejected: md+=['','GT-B 探测继续使用原在线回执里的 Gram / gradient。第一次跨进程重建在绝对 Gram 阈值处被拦截；复测按 float32 尺度记录差异，未替换原模型、末端步、活动掩码或验收规则。']
    if rescue:
        for z in rescue: md+=['',f'{z["origin"]}：首个救援 trial `{z["status"]}`，ρ = {float(z["rho"]):.4g}，最终完整恢复：{"通过" if z["physical_pass"] else "未达标"}。']
    if not all(z['verified_descent'] for z in g['T']): md+=['','未通过的状态只表明本次审计方向未发现可复现下降，不能判定局部极小值。']
    md+=['','## C：缩小有限差分步长能否稳定低秩修正？','',
         '在 Spot 停滞中心与独立混合初值，对每条方向扫描 h、h/2、h/4、h/8，每个正负端点各复拍三次。稳定门槛是相邻尺度 cosine ≥0.90、修正变化 ≤0.50×、两尺度信号均 ≥3× 重复噪声，且 odd/even closure 通过。','']
    for z in g['C']['states']: md.append(f'- {z["state"]}：{z["rows"]} 个尺度条目、{len(z["stable_directions"])} 个稳定方向（{", ".join(z["stable_directions"]) or "无"}）。')
    for z in g['C']['stable_pairs']:
        md.append(f'- {z["arm"]} / {z["direction"]}，较小步长 {z["smaller_scale"]:.3g}h：相邻余弦 {z["cosine"]:.3f}，修正变化比 {z["change_ratio"]:.3f}。')
    md+=['',f'C2 固定状态对照：`{g["C2_fixed"]["status"]}`。完整在线 C2 未运行。','',
         '## 计费与范围','',
         f'本轮在线共 **{len(m)}** 臂（'+ '；'.join(f'{k} {n}' for k,n in count.items())+f'），优化时间 **{sum(z["seconds"] for z in m):.2f} 秒**、原生训练图 **{sum(z["images"] for z in m):,}** 张；独立诊断 **{sum(z["audit_images"] for z in timing if z["mode"]=="fixed_state"):,}** 张。两枚新 seed 是配对探索，结论覆盖本次灯阵和初值。E35 历史臂与新臂分列，不混计。', '',
         '原生输入、相机矩阵、预算查询、候选及分支账本见证据归档。目标 HDR 捕获保留在 E35 固定归档中，本轮引用并校验其解码后 SHA256，不重复提交。没有提交缓存或逐查询截图。','',
         '## 复核','',
         '```powershell','python mvp/blackbox_e36_o_report.py --verify','```','',
         '原生复跑使用 E35 隔离工程及其冻结设置，再串行执行 `python mvp/blackbox_e36_o.py --stage U`、`python mvp/blackbox_e36_o.py --stage D`。生成报告使用 `python mvp/blackbox_e36_o_report.py`。证据索引记录 E35 目标归档、各阶段运行源码与原生回执的 SHA256。','']
    overrun=[z for z in timing if z['mode']=='online' and (z.get('dispatch_overrun_s') or 0)>0]
    if overrun:
        md[md.index('## 复核'):md.index('## 复核')]=[f'{len(overrun)} 个在线臂有截止时在途查询返回，最大尾部 {max(z["dispatch_overrun_s"] for z in overrun):.3f} 秒；查询已计费，但均未进入 incumbent。','']
    (dest/'README.md').write_text('\n'.join(md),encoding='utf-8')


def verify_public(dest):
    idx=read(dest/'evidence-index.json')
    for name,rec in idx['archives'].items():
        p=dest/name
        if p.stat().st_size!=rec['bytes'] or sha(p)!=rec['sha256']: raise ValueError(f"Evidence archive hash: {name}")
        expected={k:v for k,v in idx['members'].items() if v['archive']==name}
        with zipfile.ZipFile(p) as z:
            if sorted(z.namelist())!=sorted(expected): raise ValueError(f"Evidence archive membership: {name}")
            for key,v in expected.items():
                data=z.read(key)
                if len(data)!=v['bytes'] or hashlib.sha256(data).hexdigest()!=v['sha256']:
                    raise ValueError(f"Evidence archive member hash: {key}")
    for key,value in idx['files'].items():
        if text_sha(dest/key)!=value: raise ValueError(f"Evidence text hash: {key}")
    print(f"Verified {len(idx['archives'])} archives and {len(idx['members'])} members.")
    base=evidence_index(E35)
    seen=set()
    for target in idx['inherited_targets'].values():
        if target['base']!=BASE: raise ValueError("Unfrozen inherited target branch")
        for key,expected in target['files'].items():
            member=key if key in base['members'] else key+'.xor32shuffle'
            record=base['members'][member]; archive=record['archive']
            path=E35/archive
            if archive not in seen:
                if sha(path)!=base['archives'][archive]['sha256']: raise ValueError(f"Ancestor archive hash: {archive}")
                seen.add(archive)
            with zipfile.ZipFile(path) as z:
                raw=z.read(member)
            if hashlib.sha256(raw).hexdigest()!=record['sha256']: raise ValueError(f"Ancestor member hash: {member}")
            data=decode_target(raw) if record.get('codec')=='xor32shuffle' else raw
            if hashlib.sha256(data).hexdigest()!=expected: raise ValueError(f"Ancestor decoded bytes: {member}")
    print(f"Verified {len(idx['inherited_targets'])} inherited HDR target sets in {len(seen)} E35 archives.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HOME/'native'); p.add_argument('--dest',type=Path,default=DEST)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if a.verify: verify_public(a.dest)
    else: build(a.out,a.dest)


if __name__=='__main__': main()
