"""Build and verify a lossless, query-audited E29 evidence package."""

import argparse

import csv

import hashlib

import io

import json

import math

import statistics

import struct

import zipfile

from collections import Counter, defaultdict

from pathlib import Path

import numpy as np



from blackbox_e26 import read, dump, digest

from blackbox_e28_report import write_csv

from blackbox_e29 import E28, OUT, BASE, A, SEEDS, sha

from blackbox_e29_analysis import decide, rows, gram_parts



AUDITS = {'R-target','B','C-Gram','G-parity','G-checkpoint','F-gauge'}

COMPLETE = {'completed_pass','completed_fail','completed_audit','completed_diagnostic'}





def load_csv(path):

    return rows(path) if path.is_file() else []





def csv_bytes(data):

    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))





def status(a,r,g):

    if r:

        if r.get('status')=='completed':

            if a['stage'] in AUDITS: return 'completed_audit'

            if a['stage']=='F' and a['label']!='F0' or a['id'].endswith('Off-double'): return 'completed_diagnostic'

            return 'completed_pass' if r['pass'] else 'completed_fail'

        if a['stage']=='G-parity' and a['policy'] in ('e28-parity','e28-spot-audit') and r.get('stop') in ('spot_api_and_jacobian','fixed_gpu_parity'):

            return 'completed_audit'

        return {'failed':'execution_error','incomplete':'not_run','not_run':'not_run','sampling_failed':'sampling_failed'}.get(r.get('status'),'execution_error')

    if a['gate'] and g['ready'] and a['case'] not in g['selected']: return 'not_triggered'

    return 'not_run'





def native_ledger(ident, expected_cap, r, journal, profile):

    n=diagnostic=hard=off=0

    issues=[]

    for i,q in enumerate(journal,1):

        c,a=int(q['cameras']),int(q['diagnostic_cameras']); views=[p for p in q['views'].split(';') if p]

        if c!=n:

            if c-n!=len(views) or len(views)!=len(set(views)) or a<diagnostic: issues.append(f'{ident}: bad online transition at row {i}')

            if q['shadows']=='None': off+=c-n

            else: hard+=c-n

        elif a==diagnostic and c>0 and views: issues.append(f'{ident}: no image charged at row {i}')

        elif a<diagnostic: issues.append(f'{ident}: audit counter reversed')

        n,diagnostic=c,a

    if n!=r['cameras'] or n>expected_cap or r['cap']!=expected_cap: issues.append(f'{ident}: camera total or cap mismatch')

    if len(profile)==1:

        p=profile[0]; measured=tuple(int(p[x]) for x in ('cameras','hard','off','diagnostic','acceptance'))

        if measured!=(n,hard,off,r['auditCameras'],r['acceptanceCameras']): issues.append(f'{ident}: native camera split differs from profile')

    else: issues.append(f'{ident}: missing or duplicate profile')

    if r.get('cameras') and r['firstIncumbentCamera']>=0 and not 0<=r['firstPassCamera']<=r['firstIncumbentCamera']<=n:

        issues.append(f'{ident}: first successful candidate and incumbent out of order')

    return issues





def checkpoint_header(file):

    payload=file.read_bytes(); body=payload[:-32]

    if len(body)<2 or hashlib.sha256(body).digest()!=payload[-32:]: raise ValueError('Invalid checkpoint checksum')

    length=0; start=0

    for i in range(5):

        b=body[i]; length|=(b&127)<<(i*7)

        if b<128: start=i+1; break

    if not start or length>len(body)-start: raise ValueError('Invalid checkpoint header length')

    return json.loads(body[start:start+length])





def checkpoint_comparison(out,arms,get):

    results=[]

    for a in arms:

        if a['stage']!='G-checkpoint' or a['label']!='restart': continue

        ident=a['id']; other=ident.replace('-restart','-continuous',1)

        d=out/'arms'/ident; b=out/'arms'/other; state=d/'checkpoint-v2.state'; r=get(ident); base=get(other)

        row=dict(case=a['case'],continuous=other,restart=ident,available=bool(r and base and state.is_file()))

        if row['available']:

            cp=checkpoint_header(state)

            def scrub(q): return [{k:v for k,v in x.items() if k not in ('arm','seconds','diagnostic_cameras')} for x in q]

            q1,q2=[load_csv(x/'query-log.csv') for x in (b,d)]

            trace=scrub(q1)==scrub(q2)

            branches=scrub(load_csv(b/'branch-trace.csv'))==scrub(load_csv(d/'branch-trace.csv'))

            rng=scrub(load_csv(b/'cma-draws.csv'))==scrub(load_csv(d/'cma-draws.csv')) if cp['boundary']=='cma_handoff' else None

            finished=all(t.get('status')=='completed' for t in (r,base))
            exact=finished and trace and branches and rng is not False and all(r.get(k)==base.get(k) for k in ('final','pass','legal','loss','cameras','models','accepted','stop','firstIncumbentCamera'))
            delta=max((abs(x-y) for x,y in zip(r.get('final',[]),base.get('final',[]))),default=math.inf)
            final_f_delta=abs(r.get('loss',math.inf)-base.get('loss',math.inf))
            approximate=finished and r.get('legal') and base.get('legal') and r['pass']==base['pass'] and delta<=1e-5 and final_f_delta<=1e-8+1e-3*base['loss']
            first_diff=next(((x,y) for x,y in zip(scrub(q1),scrub(q2)) if x!=y),None)
            row.update(boundary=cp['boundary'],state_sha256=sha(state),query_equal=trace,decisions_equal=branches,cma_draws_equal=rng,
                       final_equal=r.get('final')==base.get('final'),loss_equal=r.get('loss')==base.get('loss'),exact=exact,
                       convergence='exact' if exact else 'approximate' if approximate else 'divergent' if finished else 'execution_error',
                       encoded_max_delta=delta, loss_absolute_delta=final_f_delta,
                       first_different_camera=first_diff[0]['cameras'] if first_diff else None,
                       first_different_phase=first_diff[0]['phase'] if first_diff else None,
                       first_different_same_encoded_theta=first_diff[0]['theta']==first_diff[1]['theta'] if first_diff else None,
                       boundary_cameras=cp['result']['cameras'],continuous_cameras=base['cameras'],restart_cameras=r['cameras'],
                       extra_optimization_images=r['cameras']-base['cameras'],
                       continue_stop=base['stop'],resume_stop=r['stop'],gaussian_calls=cp['gaussianCalls'],
                       stalled_models=(cp.get('trust') or {}).get('stalledModels'),accepted_at_boundary=cp['result']['accepted'])
        results.append(row)

    return results





TARGET_SUFFIX = '.rgb.xor32shuffle'


def encode_target(payload):
    """XOR each RGB word with the preceding pixel's same channel, then deinterleave bytes."""
    words=np.frombuffer(payload,dtype='<u4').reshape(-1,3)
    delta=words.copy()
    np.bitwise_xor(words[1:],words[:-1],out=delta[1:])
    return delta.view(np.uint8).reshape(-1,4).T.copy().tobytes()


def decode_target(payload):
    byte_columns=np.frombuffer(payload,dtype=np.uint8).reshape(4,-1).T.copy()
    delta=byte_columns.view('<u4').reshape(-1,3)
    return np.bitwise_xor.accumulate(delta,axis=0,dtype=np.uint32).astype('<u4',copy=False).tobytes()


def zip_sources(dest, prefix, files, raw_limit=85_000_000, *, encode_targets=False):

    """Split by uncompressed sizes, so every individual part fits GitHub's file limit."""

    groups=[]; group=[]; size=0

    for member,path in files:

        n=path.stat().st_size

        if n>raw_limit: raise ValueError(f'Oversize evidence member: {path}')

        if group and size+n>raw_limit: groups.append(group); group=[]; size=0

        group.append((member,path)); size+=n

    if group: groups.append(group)

    index={}

    for i,g in enumerate(groups,1):

        p=dest/f'{prefix}-{i:02d}.zip'

        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:

            members=[]
            for member,path in g:
                if encode_targets and member.endswith('.rgb'):
                    member=member.removesuffix('.rgb')+TARGET_SUFFIX
                    z.writestr(member,encode_target(path.read_bytes()))
                else:
                    z.write(path,member)
                members.append(member)
        index[p.name]=dict(sha256=sha(p),members=members)

    return index





def export(out,dest,archives):

    dest.mkdir(parents=True,exist_ok=True)

    plans=sorted(out.glob('manifest-r*.json'),key=lambda p:p.stat().st_mtime_ns)

    if not plans: raise ValueError('No preregistration')

    main=read(plans[-1]); arms=main['arms']; reuses=main['e28_reuse']

    for p in plans: (dest/p.name).write_bytes(p.read_bytes())
    native_source={}
    for p in plans:
        m=read(p); z=out/f'native-source-{m["revision"]}.zip'
        if z.is_file():
            native_source[m['code']]=dict(file=z.name,sha256=sha(z),manifest=p.name)
            if archives: (dest/z.name).write_bytes(z.read_bytes())

    stage_inputs={}; case_inputs={}; source_codes={}

    frozen_set=sorted(out.glob('frozen-*.json'),key=lambda p:p.stat().st_mtime_ns)
    for p in frozen_set:

        f=read(p)

        for a in f['arms']: stage_inputs[a['id']]=a;source_codes[a['id']]=f['source_sha256']

        for c in f['cases']: case_inputs[c['id']]=c

    historical=zipfile.ZipFile(E28/'raw-parameters.zip'); lists={}; checks=[]

    def evidence(ident,name):

        if ident in reuses:

            path=f"arms/{reuses[ident]['arm_id']}/{name}"

            return historical.read(path) if path in historical.namelist() else None

        p=out/'arms'/ident/name

        return p.read_bytes() if p.is_file() else None

    def get(i):

        if i not in lists:

            data=evidence(i,'result.json'); lists[i]=json.loads(data) if data else None

        return lists[i]

    def summary_rows(i,name):

        data=evidence(i,name); return csv_bytes(data) if data else []

    gates=decide(out,arms,get)

    trials=[]; state_rows=[]; misc=defaultdict(list); query_index=[]; target_index={}; scenes={}; figure_index=[]; files=[]; pairs=[]

    archived_ids=set(); checkpoint_files=[]; spectra=[]; coupling=[]

    z=zipfile.ZipFile(dest/'raw-parameters.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) if archives else None

    for a in arms:

        ident=a['id']; resolved=a.get('reuse',ident); r=get(resolved); g=gates.get(a['gate'],{})

        st=status(a,r,g); gate_ready=g.get('ready'); required=not a['gate'] or gate_ready and a['case'] in g['selected']

        reason=(r or {}).get('reason') or (r or {}).get('stop') or a.get('pending','')

        if not r and not reason:

            reason='gate prerequisite incomplete' if a['gate'] and not gate_ready else g.get('reason') or 'no native completion receipt'

        base={k:a[k] for k in ('id','stage','case','policy','method','cap','seed','label','gate')}

        base.update(state=st,required=bool(required),reason=reason,run_id=resolved,e28_arm=reuses.get(resolved,{}).get('arm_id',''))

        state_rows.append(base)

        if required and st not in COMPLETE: checks.append(f'{ident}: required arm {st}: {reason}')

        if not r or st not in COMPLETE: continue

        base=dict(base)

        for k in ('initialLoss','loss','cameras','auditCameras','acceptanceCameras','models','accepted','firstPassCamera','firstPassSeconds','firstIncumbentCamera','firstIncumbentSeconds','optimizationSeconds','seconds','maxCm','maxRelative','maxColor','heldRaw','heldLog','heldDisplay','legal','pass','stop'):

            base[k]=r[k] if k in r else None

        if a['stage']=='F' and a['label']!='F0': base['pass']=None

        for k in ('heldRaw','heldLog','heldDisplay'):

            if not math.isfinite(base[k] if base[k] is not None else math.nan): base[k]=None

        case=case_inputs.get(a['case']) or (main['cases'].get(a['case'],{}) if isinstance(main['cases'],dict) else {})

        launch=stage_inputs.get(resolved,{})

        base['target_sha256']=r['targetSha256']; base['scene_sha256']=case.get('scene_sha256'); base['historical_cameras']=case.get('historical_cameras')

        base['native_initial_sha256']=hashlib.sha256(struct.pack(f'<{len(r["initial"])}d',*r['initial'])).hexdigest()

        base['native_truth_sha256']=hashlib.sha256(struct.pack(f'<{len(r["truth"])}d',*r['truth'])).hexdigest()

        for k,field in [('positionCm','median_cm'),('intensityRelative','median_rel'),('colorError','median_color')]:

            if r.get(k): base[field]=statistics.median(r[k])

        for k in ('directionDegrees','outerDegrees','innerDegrees'):

            base[k+'_max']=max(r[k]) if r.get(k) else None

        if base['state'] in ('completed_audit','completed_diagnostic'):

            base['pass']=None

        retakes=summary_rows(resolved,'view-metrics.csv')

        for field in ('raw_nrmse','log_nrmse','display_nrmse'):

            vals=[float(x[field]) for x in retakes if x['state']=='final' and x['role']=='train_retake' and math.isfinite(float(x[field]))]

            base['high_'+field]=math.sqrt(statistics.mean(x*x for x in vals)) if vals else None

        trials.append(base)

        target_key=case.get('e28Target')

        if not target_key:

            # Older plan stored only case IDs. Recover key by train hash, with full frame digest in E28 receipt.

            keys=[p.stem for p in (out/'targets').glob('*.json') if read(p)['hash']==r['targetSha256']]

            match=reuses.get(resolved,{}).get('target_id'); target_key=match or (keys[0] if len(keys)==1 else None)

        if not target_key: checks.append(f'{ident}: missing immutable target recipe');

        else:

            t=out/'targets'/f'{target_key}.json'

            receipt=read(t)

            if receipt['hash']!=r['targetSha256'] or launch and launch.get('frames_sha256')!=receipt['framesSha256']:

                checks.append(f'{ident}: frozen target mismatch')

            target_index[target_key]=receipt

        if resolved in archived_ids: continue

        archived_ids.add(resolved)

        trace=summary_rows(resolved,'query-log.csv'); profile=summary_rows(resolved,'profiling.csv')

        checks.extend(native_ledger(resolved,a['cap'],r,trace,profile))

        if resolved in reuses:

            if hashlib.sha256(evidence(resolved,'result.json')).hexdigest()!=reuses[resolved]['result_sha256']: checks.append(f'{resolved}: E28 committed receipt changed')

        else:

            if not launch or launch.get('target_sha256')!=r['targetSha256'] or source_codes.get(resolved)!=r['sourceSha256']:
                checks.append(f'{resolved}: mismatch with frozen launch or code receipt')
            if archives and r['sourceSha256'] not in native_source:
                checks.append(f'{resolved}: native source revision not archived')

            native=evidence(resolved,'frozen-render-inputs.json')

            if native:

                frozen=json.loads(native)

                for k in ('initial','truth'):

                    if frozen.get(k+'Float64Sha256')!=base['native_'+k+'_sha256']: checks.append(f'{resolved}: native parameter receipt {k} differs')

            else: checks.append(f'{resolved}: missing native parameters')

        if r.get('cameras') and not r.get('legal'): checks.append(f'{resolved}: illegal final incumbent')

        query_index.append(dict(id=resolved,actual_arm=r['id'],cap=r['cap'],member=f'arms/{resolved}/query-log.csv',cameras=r['cameras'],

                                rows=len(trace),sha256=hashlib.sha256(evidence(resolved,'query-log.csv') or b'').hexdigest()))

        if data:=evidence(resolved,'scene.json'):

            h=hashlib.sha256(data).hexdigest(); scenes[h]=json.loads(data); base['camera_scene_receipt']=h

        d=out/'arms'/resolved

        public_csv=('profiling','view-metrics','cma-handoff','cma-trials','spot-normal','spot-extra-probes','weak-direction-scan','gpu-parity','gpu-column-errors',

            'spot-view-normal','spot-lamp-sensitivity','mixed-online-gram','spot-gpu-acceptance','camera-matrices','native-lights','secant-updates','secant-fd-comparison','jacobian-refresh','visual-stop','search-controller','gt-replay','reference-gauge','histogram-trials','view-branches')

        for name in public_csv:

            misc[name].extend(dict(x,run_id=resolved) for x in summary_rows(resolved,name+'.csv'))

        if a['stage'] in ('B','C-Gram'):
            layout=summary_rows(resolved,'layout-audit.csv')
            if len(summary_rows(resolved,'spot-view-normal.csv'))!=3:
                checks.append(f'{resolved}: missing matched per-view normal equations')
            if a.get('e29Scan'):
                scan=summary_rows(resolved,'weak-direction-scan.csv')
                if not scan or any(q['legal']=='1' and not all(q.get('train_'+x+'_by_view') for x in ('raw','log','display')) for q in scan):
                    checks.append(f'{resolved}: incomplete native weak-direction image metrics')
            for row in summary_rows(resolved,'spot-normal.csv'):
                jj,bb=gram_parts(row,layout);spectra.append(jj);coupling.extend(bb)
            for row in summary_rows(resolved,'spot-view-normal.csv'):
                jj,bb=gram_parts(row,layout)
                misc['spot-view-spectrum'].append(dict(jj,view=row['view'],gradient_norm_over_full=row['gradient_norm_over_full']))
                misc['spot-view-block-coupling'].extend(dict(q,view=row['view']) for q in bb)
        if a['stage'] in ('B-plane','C-ratio'):
            models=summary_rows(resolved,'mixed-online-gram.csv')
            if not models and r.get('models',0): checks.append(f'{resolved}: transformed chart model spectra unavailable')
            for row in models:
                j,_=gram_parts(dict(row,state=row['segment'],f=''),summary_rows(resolved,'layout-audit.csv'))
                misc['conditional-coordinate-spectrum'].append(dict(j,cameras=row['cameras'],local_model=row['local_model']))

        if z:

            names={p.name for p in d.glob('*') if p.is_file() and p.suffix in ('.csv','.json')} if d.exists() else set()

            names.update(['result.json','query-log.csv','frozen-render-inputs.json','scene.json','profiling.csv','layout-audit.csv','view-metrics.csv'])

            for name in sorted(names):

                if (data:=evidence(resolved,name)) is not None: z.writestr(f'arms/{resolved}/{name}',data)

            cp=d/'checkpoint-v2.state'

            if cp.is_file(): z.write(cp,f'arms/{resolved}/{cp.name}')

            gpu=d/'parity-pixels-v1.gz'

            if gpu.is_file(): checkpoint_files.append((f'arms/{resolved}/{gpu.name}',gpu))

            representative = {'R-OK20-baseline','R-complex-S2-L2-p1-baseline','R-complex-S2-L5-p2-baseline',

                              'A-CF-O-A2-s1701','A-WF35-A0','A-WF35-A3-s1701','A-C13-A2-s1701','A-complex-mix-C-p2-A3-s1701',

                              'C-ladder-complex-mix-p1-L12-C3-A','C-ladder-complex-mix-C-p2-L1235-B4','C-cone-complex-cones-L5-C3-C3',

                              'C-off-complex-mix-p2-Off-Off-double','F-room-GT-P35-F1-F1','F-room-GT-P35-F2-F2','F-complex-GT-P42-F3-F3','F-complex-GT-P42-F4-F4'}

            if resolved in representative:

                for p in sorted(d.glob('*-v*.png')):

                    rel=f'figures/{resolved}/{p.name}'; path=dest/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(p.read_bytes())

                    figure_index.append(dict(arm=resolved,figure=rel,sha256=sha(p)))

    superseded=[]; evidence_parts={}
    if z:
        for p in frozen_set: z.write(p,'launches/'+p.name)
        z.close()
        evidence_parts['raw-parameters.zip']=sha(dest/'raw-parameters.zip')
        superseded_path=dest/'superseded-runs.zip'
        with zipfile.ZipFile(superseded_path,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as oldz:
            for p in sorted(out.glob('superseded/*/revision.json')):
                revision=read(p); superseded.append(revision)
                oldz.write(p,'superseded/'+p.parent.name+'/revision.json')
                for ident in revision['arms']:
                    for old in sorted((p.parent/ident).glob('*')):
                        if old.suffix in ('.json','.csv','.state') and old.is_file():
                            oldz.write(old,'superseded/'+old.relative_to(out/'superseded').as_posix())
        evidence_parts[superseded_path.name]=sha(superseded_path)
    dump(dest/'native-source-index.json',native_source)
    dump(dest/'superseded-runs.json',superseded)
    dump(dest/'raw-evidence-index.json',evidence_parts)

    historical.close()

    by_trial={r['id']:r for r in trials}

    def candidate_baseline(r):

        case=r['case']; stage=r['stage']; label=r['label']

        if stage=='A': return f'A-{case}-A0'

        if stage=='C-ladder': return f'C-ladder-{case}-C3-A'

        if stage=='C-cone': return f'C-cone-{case}-H1'
        if stage=='C-ratio': return f'C-cone-{case}-{label}'
        if stage=='B-plane':
            if case in A: return f'A-{case}-A0'
            if case.startswith('complex-cones-'): return f'C-cone-{case}-C3-C3'
            return f'B-baseline-{case}-C3-A'

        if stage in ('D','D-transport'): return f'D-{case}-{r["method"]}-D0'
        if stage=='G-runtime' and label.startswith('GPU-'): return f'G-runtime-{case}-CPU-{label.split("-")[-1]}'
        if stage=='G-checkpoint' and label=='restart': return f'G-checkpoint-{case}-continuous'

        if stage=='E' and label in ('E1','E2','E3'): return f'E-{case}-E'+('0' if label=='E1' else '1')

        if stage=='F' and label in ('F2','F4','F6'): return f'F-{case[:-1]}'+{'F2':'1-F1','F4':'3-F3','F6':'5-F5'}[label]

        return None

    for r in trials:

        p=by_trial.get(candidate_baseline(r));

        if not p or p==r: continue

        matched=all(r[k]==p[k] for k in ('native_initial_sha256','native_truth_sha256','target_sha256','cap'))

        if not matched: checks.append(f"{r['id']}: unmatched pairing advertised with {p['id']}")

        pairs.append(dict(arm=r['id'],reference=p['id'],matched=matched,matched_target=r['target_sha256'],cameras_ratio=r['cameras']/p['cameras'] if p['cameras'] else None,

                          same_fd_method=r['method']==p['method'],loss_delta=r['loss']-p['loss'],newly_passed=r['pass'] and not p['pass'],
                          both_recovered=bool(r['pass'] and p['pass']),
                          optimization_wall_ratio=r['optimizationSeconds']/p['optimizationSeconds'] if p['optimizationSeconds'] else None,
                          held_log_delta=r['heldLog']-p['heldLog'] if r['heldLog'] is not None and p['heldLog'] is not None else None))

    cp=checkpoint_comparison(out,arms,lambda i: lists.get(i)); write_csv(dest/'checkpoint-replay.csv',cp)

    checks.extend(f"{r['case']}: missing or incomplete checkpoint continuation pair" for r in cp if not r.get('available') or r.get('convergence')=='execution_error')

    stage_summary={stage:dict(Counter(r['state'] for r in state_rows if r['stage']==stage)) for stage in sorted({r['stage'] for r in state_rows})}

    old_parity=load_csv(E28/'gpu-parity.csv'); parity=[]

    def parity_key(row): return tuple(row[k] for k in ('input','dimension','views','stencil','axis','what'))

    for a in arms:

        if not a.get('old_parity'): continue

        e28=[r for r in old_parity if r['arm']==a['old_parity']]

        new={parity_key(x):x for x in misc['gpu-parity'] if x['run_id']==a['id']}

        for r in e28:

            n=new.get(parity_key(r))

            parity.append(dict(old_arm=r['arm'],run_id=a['id'],input=r['input'],dimension=r['dimension'],views=r['views'],stencil=r['stencil'],axis=r['axis'],

               what=r['what'],old_pass=r['pass'],new_pass=n['pass'] if n else '',old_relative=r['relative_l2'],new_relative=n['relative_l2'] if n else '',

               new_absolute=n['absolute_l2'] if n else '',new_cosine=n['step_cos'] if n else ''))

    missing_parity=sum(x['new_pass']=='' for x in parity)
    if len({(p['old_arm'],parity_key(p)) for p in parity})!=len(parity): checks.append('Original GPU parity keys are ambiguous')
    for a in arms:
        if a.get('old_parity') and a.get('e29GpuPixels') and get(a['id']) and not (out/'arms'/a['id']/'parity-pixels-v1.gz').is_file():
            checks.append(f"{a['id']}: same-input GPU stencil archive missing")
    if gates['gpu-gram-profile']['ready'] and gates['gpu-gram-profile']['selected']:
        checks.append('GPU Gram/gradient time condition met; resident-column equivalence proof not available')

    if len(parity)!=942 or missing_parity: checks.append(f'Original GPU criteria matched: {len(parity)-missing_parity}/942')

    for name,data in misc.items(): write_csv(dest/(name+'.csv'),data)

    def label_stage(filename,stages): write_csv(dest/filename,[r for r in trials if r['stage'] in stages])

    for name,stages in [('mixed-ladder.csv',('C-ladder','C-oracle','C-off')),('cone-ablation.csv',('C-cone','C-ratio')),('reference-domain.csv',('F','F-gauge')),('gpu-end-to-end.csv',('G-runtime',))]: label_stage(name,stages)

    for name,items in [('manifest-status.csv',state_rows),('trials.csv',trials),('paired-trials.csv',pairs),('query-log-index.csv',query_index),

                       ('spot-jacobian.csv',spectra),('block-coupling.csv',coupling),('gpu-parity-replay.csv',parity)]: write_csv(dest/name,items)

    for key,t in sorted(target_index.items()):

        p=out/'targets'/f'{key}.rgb'

        if sha(p)!=t['framesSha256']: checks.append(f'{key}: frozen RGB failed full hash')

        with p.open('rb') as f:

            if hashlib.sha256(f.read(3*448*256*12)).hexdigest()!=t['hash']: checks.append(f'{key}: training float payload failed hash')

        files.extend(((p.name,p),(p.with_suffix('.json').name,p.with_suffix('.json'))))

    native_archive=zip_sources(dest,'frozen-targets',files,encode_targets=True) if archives else {}

    raw_parity=zip_sources(dest,'parity-pixels',checkpoint_files) if archives else {}

    dump(dest/'frozen-render-inputs-index.json',dict(targets=target_index,archives=native_archive,parity_pixels=raw_parity,camera_scenes=scenes,

         format='little-endian float32 RGB; 3x448x256 followed by 5x896x512, ordered by view in scene receipt',
         archive_codec='xor32shuffle-v1: same-channel word XOR against preceding pixel, then four deinterleaved byte planes; lossless.'))

    dump(dest/'render-environment.json',dict(targets=sorted({(t['unity'],t['gpu'],t['driver'],t['api']) for t in target_index.values()}),baseline=BASE))

    derived=derived_tables(trials, misc, gates)
    for name,records in derived.items(): write_csv(dest/(name+'.csv'),records)
    if archives:
        from blackbox_e29_figures import figures
        for p in figures(dest,misc,trials): figure_index.append(dict(figure=p.relative_to(dest).as_posix(),sha256=sha(p)))
    dump(dest/'figures-index.json',figure_index);dump(dest/'gates.json',gates)

    dump(dest/'checkpoint-schema.json',dict(version=2,encoding='BinaryWriter UTF-8 variable-length JSON; little-endian binary64 state and float32 residual vectors; trailing SHA256',

         boundaries=['before next full FD model','completed CMA phase before LM handoff'],not_supported=['partially scored candidate','live secant cache','view branch','live CMA generation','stochastic exploration'],

         journal='validated query and decision prefix, append after explicit process restart', approximate={'max_encoded_delta':1e-5, 'absolute_F':1e-8,'relative_F':1e-3,'equal_param_pass':True}))

    summary=dict(required=sum(r['required'] for r in state_rows),completed=sum(r['required'] and r['state'] in COMPLETE for r in state_rows),

        unique_completed=len(archived_ids),stage=stage_summary,parity_matched=len(parity)-missing_parity,parity_failed=sum(x['new_pass']=='0' for x in parity),issues=checks)

    dump(dest/'stage-summary.json',summary)

    write_readme(dest,summary,trials,gates,parity,misc,cp,archives)
    # Freeze these tables after computing the README-linked gate outcomes.
    dump(dest/'gates.json',gates)

    return summary







def derived_tables(trials, tables, gates):
    by_id={r['id']:r for r in trials}
    def median(x): return statistics.median(x) if x else None
    cma=[]; by_cma=defaultdict(list)
    for t in trials:
        if t['stage'] in ('A','A-snapshot','A-extension'): by_cma[t['stage'],t['case'],t['label']].append(t)
    for (stage,case,strategy),rr in by_cma.items():
        passed=[r for r in rr if r['pass']]; fc=[r['firstIncumbentCamera'] for r in passed if r['firstIncumbentCamera']>=0]
        cma.append(dict(stage=stage,case=case,strategy=strategy,executed=len(rr),passed=len(passed),expected=1 if strategy in ('A0','A1') else 3,
                        f_median=median([r['loss'] for r in rr]),f_worst=max(r['loss'] for r in rr),first_incumbent_cameras_median=median(fc),
                        total_images_median=median([r['cameras'] for r in rr]),wall_seconds_median=median([r['optimizationSeconds'] for r in rr]),
                        historical_cost=rr[0].get('historical_cameras')))
    by_visual=defaultdict(list)
    for v in tables['visual-stop']: by_visual[v['run_id']].append(v)
    visual=[]; by_strategy=defaultdict(list)
    for r in trials:
        if r['stage']!='E' or r['label'] not in ('E0','E1','E2','E3'): continue
        history=by_visual[r['run_id']]; ref=by_id.get('E-'+r['case']+'-E1')
        def first(k): return next((v for v in history if v[k]=='1' and v['incumbent']=='1'),{})
        strict,practical=first('strict'),first('practical'); stop=r['stop'] in ('visual_stall','visual_incumbent')
        h=(r['heldLog']-ref['heldLog']) if ref and ref['heldLog'] is not None and r['heldLog'] is not None else None
        data=dict(id=r['id'],case=r['case'],label=r['label'],tracked_candidates=len(history),parameter_pass=r['pass'],
                  total_cameras=r['cameras'],wall_seconds=r['optimizationSeconds'],first_strict_camera=strict.get('cameras'),first_strict_seconds=strict.get('seconds'),
                  first_practical_camera=practical.get('cameras'),first_practical_seconds=practical.get('seconds'),
                  visual_stop=stop,visual_stop_without_parameter_recovery=stop and not r['pass'],held_log_delta_vs_E1=h,
                  held_log_degraded_vs_E1=bool(h is not None and h>max(.005,.2*ref['heldLog'])))
        visual.append(data); by_strategy[r['label']].append(data)
    from blackbox_e29 import E
    base={r['case']:r for r in by_strategy['E1']}; cmp={r['case']:r for r in by_strategy['E2']}
    ready=len(base)==len(cmp)==len(E)
    if ready:
        preserved=all(not base[c]['parameter_pass'] or cmp[c]['parameter_pass'] for c in E[:4])
        difficult=all(not base[c]['parameter_pass'] or cmp[c]['parameter_pass'] for c in E[4:])
        ratio=median([cmp[c]['total_cameras'] for c in E[:4]])/max(1,median([base[c]['total_cameras'] for c in E[:4]]))
        verdict=dict(ready=True,passed=preserved and difficult and ratio<=.85,successful_controls_preserved=preserved,difficult_coverage_preserved=difficult,successful_control_image_ratio=ratio)
    else: verdict=dict(ready=False,passed=None)
    gates['e2-visual-efficiency']=verdict
    gpu=[]
    for case in sorted({r['case'] for r in trials if r['stage']=='G-runtime'}):
        for device in ('CPU','GPU'):
            rr=[r for r in trials if r['stage']=='G-runtime' and r['case']==case and r['label'].startswith(device)]
            if not rr: continue
            gpu.append(dict(case=case,device=device,repeats=len(rr),passed=sum(bool(r['pass']) for r in rr),
                            f_median=median([r['loss'] for r in rr]),f_worst=max(r['loss'] for r in rr),
                            wall_seconds_median=median([r['optimizationSeconds'] for r in rr]),cameras_median=median([r['cameras'] for r in rr]),
                            first_incumbent_median=median([r['firstIncumbentCamera'] for r in rr if r['firstIncumbentCamera']>=0]),
                            held_log_median=median([r['heldLog'] for r in rr if r['heldLog'] is not None])))
    return {'cma-strategy-summary':cma,'visual-stop-summary':visual,'gpu-device-summary':gpu}


def write_readme(dest, overall, trials, gates, parity, tables, cp, archives):

    from blackbox_e29 import E, MIX

    grouped=defaultdict(list)

    for t in trials: grouped[t['stage']].append(t)

    def fraction(v): return f"{sum(r['state']=='completed_pass' for r in v)}/{len(v)}" if v else '未完成'

    def query(v):

        q=[r['firstIncumbentCamera'] for r in v if r.get('firstIncumbentCamera',-1)>0]

        return f'{statistics.median(q):g}' if q else '—'

    lines=['# E29 · Unity 原生黑盒灯光恢复', '',

           f"**执行完整性：{overall['completed']}/{overall['required']} 个必做或已触发条目完成；{overall['unique_completed']} 份独立运行回执。**",

           f"冻结基线：`{BASE}`。状态以 [逐臂对账](manifest-status.csv) 为准。未执行、进程错误和已完成但未达标分开计数。", '',

           '三视角 448×256 线性 HDR Signed Log RGB 拟合；三视角 896×512 重拍、两视角 896×512 留出只用于测量。',

           'Point 用 GPU C3；Spot 与混合主线保留 CPU C3-A。全局排名由合法、已原生评分灯阵的最低训练 F 决定；参数和留出只按记录离线评分。',

           'E29 方法由独立批处理入口显式启用，默认 Unity 求解器未切换。', '', '## R · 输入与回归', '',

           f"回归恢复 {fraction(grouped['R'])}。帧文件、相机、资产和参数索引见 [冻结输入](frozen-render-inputs-index.json)。E28 的六个历史 A0 均无可恢复的在线状态；本轮新的暂停试验不补写历史空缺。"]

    if tables['gt-replay']:

        replay=[float(r['repeated_raw_nrmse']) for r in tables['gt-replay']]

        scores=[float(r['raw_nrmse']) for r in tables['gt-replay'] if math.isfinite(float(r['raw_nrmse']))]

        lines.append(f"本轮目标复拍 {len(replay)} 个视角分辨率组合；单次重复 Raw NRMSE 最大 `{max(replay):.4g}`，有线性目标的 GT 重放最大 `{max(scores,default=0):.4g}`。")

    lines.extend(['','## A · CMA 搜索与顺序', '', '用同一三视角 F 比较原始起点 CMA、LM 前缀与 A0 终点重启，检验不同原生场景中是否存在可用局部搜索盆地。快照重启按增量预算计，另列到达快照的历史图数。三种子是同一起点的重复。','',

                  '| 起点 | A0 C3 | A1 B4 | A2 CMA→LM | A3 LM→CMA→LM | A2 / A3 首次达标中位图数 |',

                  '|---|---:|---:|---:|---:|---:|'])

    for name in A:

        rs=[r for r in grouped['A'] if r['case']==name]; a0,a1,a2,a3=[[r for r in rs if r['label']==label] for label in ('A0','A1','A2','A3')]

        lines.append(f'| {name} | {fraction(a0)} | {fraction(a1)} | {fraction(a2)} | {fraction(a3)} | {query(a2)} / {query(a3)} |')

    ga=gates['cma-budget-tail']; novel=ga['evidence'].get('novel_majorities',[])
    r_control=[r for r in grouped['A'] if r['case']=='CF-O' and r['label']=='A2']
    if len(r_control)==3:
        lines.extend(['',f"CF-O 阳性对照从原始起点 CMA→LM 的实际总用图为 {', '.join(f'{r["cameras"]:,}' for r in r_control)}。"])
    if grouped['A-snapshot']:
        lines.append(f"快照臂恢复 {fraction(grouped['A-snapshot'])}；逐种子起点历史成本、最终 F 最差值/中位数及总用图见 [策略汇总](cma-strategy-summary.csv)。")
    a3_ids={r['run_id'] for r in grouped['A'] if r['label']=='A3'}
    prefix_counts=Counter(r['prefix_kind'] for r in tables['cma-handoff'] if r['run_id'] in a3_ids)
    if prefix_counts:
        lines.append('A3 前缀：'+'、'.join(f'`{k}` {v} 次' for k,v in sorted(prefix_counts.items()))+'。两种顺序同时改变 CMA 中心和最终 LM 剩余预算。')

    lines.extend(['',f"跨起点推进门槛：{'尚未测齐' if not ga['ready'] else '通过' if ga['evidence']['candidate_mainline'] else '未通过'}；新增多数种子恢复：{', '.join(novel) if novel else '无已确认条目'}。",

       '', '## B / C · Spot 可辨识性、场景遮挡和规模阶梯', '',

       f"固定状态模型 {len(tables['spot-normal'])} 组（B Spot 审计与 C 阶梯复拍分列），真实弱方向扫描 {len(tables['weak-direction-scan'])} 点，合法复拍 {sum(x['legal']=='1' for x in tables['weak-direction-scan'])} 点。投影秩阈值为相对 Gram 特征值 `1e-9`，未使用 LM 阻尼。",

       f"原色/彩色混合阶梯恢复 {fraction(grouped['C-ladder'])}；单灯隔离 {fraction(grouped['C-oracle'])}；标准 4,725 图匹配 Off {fraction([r for r in grouped['C-off'] if r['cap']==4725])}；锥角专项 {fraction(grouped['C-cone'])}。", '',

       '| 原始混合起点 | L1+L2 | L1+L2+L3 | L1+L2+L3+L5 | 七灯 |', '|---|---:|---:|---:|---:|'])

    for name in MIX:

        cs=[name+'-L'+suffix for suffix in ('12','123','1235')]+[name]

        lines.append('| '+name+' | '+' | '.join(fraction([r for r in grouped['C-ladder'] if r['case']==c]) for c in cs)+' |')

    from blackbox_e29 import SPOT
    proof=gates['beam-plane-coupling']['evidence']
    if proof:
        lines.extend(['','| Spot 样本 | 方向耦合信号 | 较大合法弱响应点 |','|---|:---:|---:|'])
        for name in SPOT:
            if name in proof:
                q=proof[name]
                lines.append(f"| {name} | {'有' if q['coupled'] else '无'} | {len(q['weak_scales'])} |")
    lines.extend(['',
        f"C 阶梯记录 {len(grouped['C-Gram'])}/48 个固定状态完整 Gram，另存 {len(tables['mixed-online-gram'])} 个在线模型（含坐标条件臂）；固定状态复拍与原在线模型不混用。",
        f"Spot 平面坐标 / 内外锥角比率条件：{gates['beam-plane-coupling']['selected'] or '无已触发样本'} / {gates['cone-compensation']['selected'] or '无已触发样本'}。",
        f"平面坐标条件臂恢复 {fraction(grouped['B-plane'])}；原始空间与替代坐标的比较维持相同灯阵、目标和预算。",
        '', '## D / E · 更少完整模型与视觉停止', '',

        f"割线审计 {len(tables['secant-fd-comparison'])} 组。割线更新使用已接受状态的真实完整残差和实际合法步；未验证切图运输的臂重建完整 FD。",

        f"Point 割线推广门槛：{'尚未测齐' if not gates['point-secant-speedup']['ready'] else '通过' if gates['point-secant-speedup']['selected'] else '未通过'}。",

        '训练视觉门槛按最差视角；Display 使用固定 `LinearToGamma(1-exp(-max(0,x)))`。strict：Log/Display 均 ≤0.5%；practical：Log ≤2%、Display ≤1%。', '',

        '| 停止策略 | 成功控制恢复 | 困难控制恢复 | 中位用图 | 触发视觉停但未恢复 |', '|---|---:|---:|---:|---:|'])

    for label in ('E0','E1','E2','E3'):

        v=[r for r in grouped['E'] if r['label']==label]; val=[r['cameras'] for r in v]

        lines.append(f"| {label} | {fraction([r for r in v if r['case'] in E[:4]])} | {fraction([r for r in v if r['case'] in E[4:]])} | {statistics.median(val) if val else '—'} | {sum(r.get('stop') in ('visual_stall','visual_incumbent') and not r['pass'] for r in v)} |")

    d1=gates['point-secant-speedup']['evidence'].get('1',{})
    if d1.get('n'):
        lines.extend(['',f"D1 Point 成功对照保留 {d1['passes']}/3；配对首次达标图数中位比 `{d1['camera_ratio']:.3f}×`，配对优化墙钟中位比 `{d1['wall_ratio']:.3f}×`。"])
    e2=gates['e2-visual-efficiency']
    lines.extend(['',f"E2 效率门槛：{'尚未测齐' if not e2['ready'] else '通过' if e2['passed'] else '未通过'}。训练首次达标与留出退化分列在 [停止对账](visual-stop-summary.csv)。",
                  f"CDF 附加臂的遮挡吸引域条件：{gates['l6-like-visibility']['selected'] or '无已触发样本'}。",'','## F · 曝光、白平衡和显示域', '',

      f"参考域完成 {len(grouped['F'])}/21 臂；曝光/色度 gauge 固定状态扫描实际记录 {len(tables['reference-gauge'])} 点。曝光、白平衡在 HDR 域施加；显示域使用 Reinhard+sRGB，不对显示目标重复映射。",

      '非匹配目标按图像与物理参数偏差分别报告。显示域没有可比线性 HDR NRMSE 的列留空。'])
    by_id={r['id']:r for r in grouped['F']}
    calibration=[]
    for r in grouped['F']:
        if r['label'] not in ('F2','F4','F5'): continue
        other={'F2':'F1','F4':'F3','F5':'F6'}[r['label']]; ref=by_id.get('F-'+r['case'][:-1]+other[-1]+'-'+other)
        if ref: calibration.append((r,ref))
    if calibration:
        lines.extend(['','| 匹配目标校准对照 | 未校准 F → 正确映射 F | 最大有效强度误差 |', '|---|---:|---:|'])
        for r,ref in calibration:
            lines.append(f"| {r['case'][:-3]} {ref['label']}→{r['label']} | {ref['loss']:.4g} → {r['loss']:.4g} | {100*ref['maxRelative']:.2f}% → {100*r['maxRelative']:.2f}% |")
    lines.extend(['',
      '## G · 数值与断点工程验收', '',

      f"原阈值：复验对应 {overall['parity_matched']}/942 项，已复验失败 {overall['parity_failed']} 项；其中历史同条异常仍失败 {sum(p['new_pass']==p['old_pass']=='0' for p in parity)} 项。热重复 {len(grouped['G-runtime'])}/30。精确暂停核对 {sum(bool(x.get('exact')) for x in cp)}/{len(cp)} 组。",

      f"断点重启近似一致 {sum(x.get('convergence')=='approximate' for x in cp)}/{len(cp)} 组，额外原生优化图逐组为 {', '.join(str(x['extra_optimization_images']) for x in cp if 'extra_optimization_images' in x) or '—'}。暂停状态通过校验，轨迹一致要求单独评定。",
      '支持完整 FD 模型边界和 CMA→LM 交接边界；动态割线缓存、尚未完成的 CMA 代、候选或视角分支不是可暂停边界。',
      f"GPU Gram 时间门槛：{'尚未测齐' if not gates['gpu-gram-profile']['ready'] else '触发' if gates['gpu-gram-profile']['selected'] else '未触发'}。热重复按灯阵、设备和重复分别保留；[设备汇总](gpu-device-summary.csv) 与匹配试次独立于 GPU 数值审计。"])
    gpu_pairs={}
    for r in grouped['G-runtime']:
        case, (_,rep)=r['case'],r['label'].split('-')
        gpu_pairs.setdefault((case,rep),{})[r['label'].split('-')[0]]=r
    joined=[(r['CPU'],r['GPU']) for r in gpu_pairs.values() if set(r)=={'CPU','GPU'}]
    if joined:
        differences=sum(a['pass']!=b['pass'] for a,b in joined)
        speeds=[a['optimizationSeconds']/b['optimizationSeconds'] for a,b in joined if b['optimizationSeconds']>0]
        if speeds:
            lines.append(f"{len(joined)} 对 CPU/GPU 终点恢复判定中有 {differences} 对不一致；配对墙钟加速中位 `{statistics.median(speeds):.2f}×`。")
    lines.extend(['',
      '## 对账与复验', '', f"台账与归档完整性检查发现 {len(overall['issues'])} 项未通过或未具备条件的检查。具体原因见 `stage-summary.json`。",

      '`trials.csv` 保存每臂结果；`paired-trials.csv` 校验目标、起点和预算。训练 F 与各域 NRMSE 分栏。',
      '[运行源码索引](native-source-index.json) 保留每一实际 Unity 构建的快照。版本替换的原始记录在 `superseded-runs.zip`，未重复计入正式成绩。',
      '固定状态审计与 A/C 的部分运行时段重叠，A/C 墙钟为观察值；D/E 的新性能臂和 G 的热重复在同一隔离工程逐臂串行运行；复用基线的独立回执和测量时段另列，烟测不计入。',

      '冻结目标是无损 RGB，使用可逆的同通道相邻像素位差分和字节平面压缩；还原命令：`python mvp/blackbox_e29_report.py --dest docs/blackbox-e29 --extract-targets <输出目录>`。',
      '严格验证：`python mvp/blackbox_e29_report.py --dest docs/blackbox-e29 --verify`。该命令对必做遗漏、超预算、历史复用或归档校验失败返回非零。', ''])

    (dest/'README.md').write_text('\n'.join(lines),encoding='utf-8')





def restore_targets(dest, idx, errors, output=None):
    seen=set()
    for name,meta in idx['archives'].items():
        p=dest/name
        if sha(p)!=meta['sha256']:
            errors.append(f'{name}: hash mismatch'); continue
        with zipfile.ZipFile(p) as z:
            if sorted(z.namelist())!=sorted(meta['members']): errors.append(f'{name}: member index differs')
            for entry in z.namelist():
                if not entry.endswith(TARGET_SUFFIX): continue
                ident=entry.removesuffix(TARGET_SUFFIX)
                if ident in seen: errors.append(f'{ident}: duplicate target file')
                seen.add(ident); t=idx['targets'].get(ident)
                data=decode_target(z.read(entry)); meta_data=z.read(ident+'.json')
                if t is None or hashlib.sha256(data).hexdigest()!=t['framesSha256'] or json.loads(meta_data)!=t:
                    errors.append(f'{ident}: archive target mismatch'); continue
                if hashlib.sha256(data[:3*448*256*12]).hexdigest()!=t['hash']:
                    errors.append(f'{ident}: decoded training hash mismatch'); continue
                if output is not None:
                    if len(ident)!=64 or any(c not in '0123456789abcdef' for c in ident):
                        errors.append(f'{ident}: invalid target identifier'); continue
                    output.mkdir(parents=True,exist_ok=True)
                    for path, chunk in ((output/(ident+'.rgb'),data),(output/(ident+'.json'),meta_data)):
                        if path.exists() and path.read_bytes()!=chunk:
                            errors.append(f'{path}: existing target differs'); continue
                        if not path.exists(): path.write_bytes(chunk)
    if seen!=set(idx['targets']): errors.append('Target archive coverage differs')
    return len(seen)


def verify(dest):

    u=read(dest/'stage-summary.json'); errors=list(u['issues']); idx=read(dest/'frozen-render-inputs-index.json'); st=rows(dest/'manifest-status.csv')

    if len(st)!=len({a['id'] for a in st}): errors.append('Duplicate logical arm IDs')

    if u['completed']!=sum(a['required']=='True' and a['state'] in COMPLETE for a in st): errors.append('Completion count differs')

    if not idx['archives'] or not (dest/'raw-parameters.zip').exists(): errors.append('Lossless evidence archives absent')

    idx_sources=read(dest/'native-source-index.json')
    for build,m in idx_sources.items():
        p=dest/m['file']
        if sha(p)!=m['sha256']: errors.append(f'{p.name}: native source archive hash mismatch');continue
        plan=read(dest/m['manifest']); want={k:v for k,v in plan['source'].items() if k.startswith('Assets/LightingMvp/') and not k.endswith('.meta')}
        with zipfile.ZipFile(p) as z:
            have={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
        if have!=want or build!=digest(have): errors.append(f'{p.name}: native source is not the launched build')
    for file,m in idx['parity_pixels'].items():
        p=dest/file
        if sha(p)!=m['sha256']: errors.append(f'{file}: GPU pixel archive hash mismatch');continue
        with zipfile.ZipFile(p) as z:
            if sorted(z.namelist())!=sorted(m['members']) or z.testzip(): errors.append(f'{file}: corrupt GPU pixel archive')
    restore_targets(dest,idx,errors)
    for name,digest_expected in read(dest/'raw-evidence-index.json').items():
        p=dest/name
        if sha(p)!=digest_expected: errors.append(f'{name}: raw record hash mismatch')
        if name!='raw-parameters.zip':
            with zipfile.ZipFile(p) as z:
                if z.testzip(): errors.append(f'{name}: prior record CRC error')

    if (dest/'raw-parameters.zip').exists():

        with zipfile.ZipFile(dest/'raw-parameters.zip') as z:
            if z.testzip(): errors.append('Raw archive CRC error')
            index=rows(dest/'query-log-index.csv')
            if len(index)!=len({a['id'] for a in index}): errors.append('Duplicate native query receipts')
            for a in index:
                aid=a['id']; data=z.read(a['member'])
                if hashlib.sha256(data).hexdigest()!=a['sha256']: errors.append(f'{aid}: archived query mismatch')
                r=json.loads(z.read(f'arms/{aid}/result.json'))
                p=csv_bytes(z.read(f'arms/{aid}/profiling.csv'))
                errors.extend(native_ledger(aid,int(a['cap']),r,csv_bytes(data),p))
            for c in rows(dest/'checkpoint-replay.csv'):
                if c['available']=='True':
                    data=z.read(f"arms/{c['restart']}/checkpoint-v2.state")
                    if hashlib.sha256(data).hexdigest()!=c['state_sha256'] or hashlib.sha256(data[:-32]).digest()!=data[-32:]:
                        errors.append(f"{c['restart']}: checkpoint checksum failed")

    if errors: raise ValueError(f"{len(errors)} verification issues; {u['completed']}/{u['required']} required rows completed. First items: {'; '.join(errors[:4])}")

    return u





def main():

    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--dest',type=Path,required=True)

    action=p.add_mutually_exclusive_group()
    action.add_argument('--verify',action='store_true');action.add_argument('--extract-targets',type=Path)
    p.add_argument('--without-archives',action='store_true');a=p.parse_args()

    try:
        if a.extract_targets is not None:
            errors=[]
            count=restore_targets(a.dest,read(a.dest/'frozen-render-inputs-index.json'),errors,a.extract_targets)
            if errors: raise ValueError('; '.join(errors[:4]))
            print(f'{count} frozen targets restored with their original hashes')
            return
        s=verify(a.dest) if a.verify else export(a.output,a.dest,not a.without_archives)

        print(f"{s['completed']}/{s['required']} mandatory or triggered rows; {s['unique_completed']} unique receipts; {len(s['issues'])} verification issues")

        if a.verify and s['issues']: raise ValueError('Verification failed')

    except ValueError as e: p.exit(1,str(e)+'\n')





if __name__=='__main__': main()
