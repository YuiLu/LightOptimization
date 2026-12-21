"""Package or verify the completed E37-O preflight and offline audits."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from blackbox_e37_o_point_parity import POINT_PASS, POINT_FAIL
from blackbox_e37_o_preflight import CANDIDATE, L0, ROOT, U0, WORK, git, sha
from blackbox_e37_o_support import CASES, distances, joint_count, match_bottleneck, pose_hash, published_arc, rows, xyz

REPORT = ROOT/'docs/blackbox-e37-o'
RUNS = ('O0', 'O1', 'O0-control')


def output_csv(p, data):
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def load(p):
    return json.loads(p.read_bytes())


def emit(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + '\n').encode('utf-8'))


def truth_catalog():
    with published_arc('independent-evaluator.zip')[0] as z:
        gt = json.loads(z.read('gt.json'))
    with zipfile.ZipFile(io.BytesIO(git('show', f'{CANDIDATE}:docs/blackbox-e32-c/frozen-inputs.zip'))) as z:
        for case in ('room-near2', 'complex-free2'):
            gt[case] = json.loads(z.read(f'evaluator/core-train/{case}/rig.json'))['lamps']
    return gt


def evaluate(truth, rig):
    ids, delta = match_bottleneck(distances([xyz(l) for l in truth], [xyz(l) for l in rig]))
    i0 = np.array([l['intensity'] for l in truth], dtype='<f4').astype(np.float64)
    i1 = np.array([rig[j]['intensity'] for j in ids], dtype='<f4').astype(np.float64)
    return dict(match_count=joint_count(truth, rig), strict_match_count=joint_count(truth, rig, .5, .01),
                position_cm=delta*100, relative_I=abs(i0-i1)/i0, estimate_slots=ids)


def rig_columns(s):
    a = np.array([float(v) for v in s.split(';')], dtype='<f4').reshape(-1, 4)
    return [{'p': dict(zip('xyz', map(float,p[:3]), strict=True)), 'intensity':float(p[3])} for p in a]


def measurements(work, dest):
    gt = truth_catalog()
    root = work/'point-parity-blind'
    physical, trials, time, checkpoints = [], [], [], []
    retakes = rows((work/'endpoint-evaluator/endpoint-images.csv').read_bytes())
    for run in RUNS:
        for ident in (*POINT_PASS, *POINT_FAIL):
            p = root/f'point-parity-{run}'/ident
            receipt = load(p/'result.json')
            truth = gt[receipt['case_id']]
            n = len(truth)
            result = {}
            for stage in ('initial', 'final'):
                rig = receipt[stage]
                error = evaluate(truth, rig)
                result[stage] = dict(passed=error['match_count']==n, joint=error['match_count'],
                                     strict=error['strict_match_count'], bottleneck=float(error['position_cm'].max()),
                                     max_relative_i=float(error['relative_I'].max()))
                for j, slot in enumerate(error['estimate_slots']):
                    physical.append(dict(case=ident, backend=run, state=stage, gt_id=j, estimate_slot=slot,
                                         pos_cm=error['position_cm'][j], relative_i=error['relative_I'][j],
                                         joint_count=error['match_count'], strict_count=error['strict_match_count'],
                                         max_cm=float(error['position_cm'].max()), median_cm=float(np.median(error['position_cm'])),
                                         max_relative_i=float(error['relative_I'].max()), median_relative_i=float(np.median(error['relative_I'])),
                                         rig_sha256=pose_hash(rig)))
            trace = rows((p/'scores.csv').read_bytes())
            start = receipt['total_time'] - receipt['lm_time']
            first_any = first_incumbent = None
            for sample in trace:
                if first_any is not None and (first_incumbent is not None or sample['new_incumbent']!='1'):
                    continue
                sample_rig = rig_columns(sample['rig_xyzI'])
                if joint_count(truth, sample_rig) != n:
                    continue
                elapsed = max(0., float(sample['elapsed_s'])-start)
                if first_any is None:
                    first_any = elapsed
                if first_incumbent is None and sample['new_incumbent']=='1':
                    first_incumbent = elapsed
            lo, hi = result['initial'], result['final']
            status = 'completed_pass' if hi['passed'] else 'completed_fail'
            a, b = receipt['initial_F'], receipt['final_F']
            def image_summary():
                found = [r for r in retakes if r['case'] == ident and r['backend'] == run]
                if len(found) != 6:
                    raise ValueError(f'Missing endpoint view rows: {run}/{ident}')
                return {f'{state}_{group}_{metric}':max(float(x[metric]) for x in found
                         if x['state']==state and x['evaluation_role']==group)
                         for state in ('initial', 'final') for group in ('train', 'held')
                         for metric in ('raw', 'log', 'display')}
            trials.append(dict(layer='P0-R Point', case=ident, backend=run, status=status,
                               result_class='physical_recovery' if hi['passed'] and not lo['passed'] else
                               'initial_pass_retained' if hi['passed'] else
                               'loss_down_no_physical_recovery' if b<a else 'no_physical_recovery',
                               stop=receipt['stop'], initial_pass=lo['passed'], final_pass=hi['passed'],
                               initial_joint=lo['joint'], final_joint=hi['joint'], initial_strict=lo['strict'], final_strict=hi['strict'],
                               initial_bottleneck_cm=lo['bottleneck'], final_bottleneck_cm=hi['bottleneck'],
                               final_max_rel_intensity=hi['max_relative_i'], first_physical_probe_s=first_any,
                               first_physical_incumbent_s=first_incumbent,
                               passed_then_lost=first_incumbent is not None and not hi['passed'],
                               best_phase=receipt['best_phase'], initial_F=a, final_F=b,
                               initial_sqrt_F=np.sqrt(a), final_sqrt_F=np.sqrt(b), **image_summary()))
            time.append(dict(layer='P0-R Point', case=ident, backend=run, online_limit_s=300,
                             optimize_s=receipt['lm_time'], remaining_s=300-receipt['lm_time'],
                             setup_s=receipt['setup_time'], initial_eval_s=receipt['candidate_time'], total_s=receipt['total_time'],
                             lm_images=receipt['lm_cameras'], total_images=receipt['total_cameras'],
                             hard_images=receipt['hard_cameras'], off_images=receipt['off_cameras'],
                             models=receipt['models'], accepted=receipt['accepted'], rejected=receipt['rejected'], stop=receipt['stop']))
            for t in (60,120,300):
                picked = [s for s in trace if float(s['elapsed_s']) - start <= t and s['new_incumbent']=='1']
                reached = receipt['lm_time'] >= t
                checkpoints.append(dict(layer='P0-R Point', case=ident, backend=run, checkpoint_s=t,
                                        status='reached' if reached else 'not_reached_early_stop',
                                        incumbent_F=picked[-1]['F'] if reached else '',
                                        carry_forward_final_F='' if reached else b, actual_stop_s=receipt['lm_time']))
    for f, frame in [('physical-errors', physical), ('paired-trials', trials), ('timing', time), ('budget-checkpoints', checkpoints)]:
        output_csv(dest/f'{f}.csv', frame)
    return trials


def package(work, dest):
    dest.mkdir(parents=True, exist_ok=True)
    gt = work/'preflight-evaluator'
    par = work/'point-parity-blind'
    support = work/'historical'
    ends = work/'endpoint-evaluator'
    for origin, names in [(gt,('repeat-audit.csv',)), (par,('baseline-parity.csv','same-backend-parity.csv')),
                          (support,('initial-support.csv','historical-starts.json','historical-input-index.json')),
                          (ends,('endpoint-images.csv','room-3319-gt-initial-final.png'))]:
        for f in names:
            shutil.copyfile(origin/f, dest/f)
    trials = measurements(work,dest)
    freeze = dict(endpoint_evaluation=load(ends/'protocol.json'), experiment='E37-O', scope='partial P0-R and historical P0-A offline support audit',
                  revisions=dict(candidate=CANDIDATE, frozen=L0, optimization=U0),
                  native_preflight=load(gt/'protocol.json'), point_runtime_crossover=load(par/'protocol.json'),
                  point_binary_receipts={r:load(par/f'binary-{r}.json') for r in RUNS},
                  historical_input_index=load(support/'historical-input-index.json'),
                  same_build_repeat={'trigger':'strict Point crossover failed', 'executed':True, 'arms':list(POINT_PASS+POINT_FAIL)},
                  point_main_limits=dict(position_cm=5, relative_intensity=.05), strict=dict(position_cm=.5, relative_intensity=.01),
                  main_scopes={'N1': '10 cm nonzero, GT intensity, main initial gate fail', 'N2':'natural nearest unique support with GT I',
                               'N3':'native Candidate S0', 'N4':'same S0 position + matched GT I', 'N5':'1 cm same directions, initial main pass'},
                  not_frozen=['Room 3301/3337 U256 actual pools and S0', 'N1/N5 legal sampled directions',
                              'Spot C3-A matched observations', 'P0-B full states and P0-C additional cameras'])
    emit(dest/'frozen-protocol.json', freeze)
    ledger=[]
    def record(group, arm, outcome, reason):
        ledger.append(dict(stage=group,arm=arm,status=outcome,reason=reason))
    for s in ('room','complex'):
        for v in (0,3,4):
            record('P0-R-GT',f'{s}-v{v}','completed_pass','repeat_compatibility_only')
    for name, layer in [('baseline-parity.csv','P0-R-Point-parity'),('same-backend-parity.csv','P0-R-Point-repeat')]:
        for row in rows((dest/name).read_bytes()):
            record(layer,row['case'],row['status'],'strict_parity_passed' if row['status']=='completed_pass' else
                   ';'.join(k for k,v in row.items() if v=='False'))
    for t in trials:
        record('P0-R-Point-physical',f"{t['case']}-{t['backend']}",t['status'],t['result_class'])
    record('P0-R','Spot-C3A-compatibility','blocked','Point compatibility failed first; Spot controls not run')
    record('P0-R','Inside-Stage-3433','blocked','historical repeatability issue unresolved; no replacement seed')
    for s in ('room','complex'):
        record('P0-A-GT',f'{s}-gt','completed_pass','exact GT render control from P0-R; no online recovery')
    for key, (_,_,_,archived) in CASES.items():
        if not archived:
            record('P0-A-inputs',key,'blocked','room seeds preselected; complete original native U256 + S0 not frozen')
        for kind in ('N1','N2','N3','N4','N5'):
            for backend in ('O0','O1'):
                record('P0-A',f'{key}-{kind}-{backend}','blocked','strict P0-R not established; no main optimization run')
    record('P0-A-conditional','10cm-conditional-extension','not_triggered','cannot evaluate trigger because main N1 not run')
    record('P0-B','point-and-spot-fixed-states','blocked','no spectrum/probe or matched continuation after compatibility blocker')
    record('P0-C','V1-V3-crossover','blocked','compatibility and legal matched starts not established')
    record('P1','Spot-and-mixed-controls','blocked','native Spot parity/recovery not run')
    record('promotion','independent-confirmation','not_triggered','no demonstrated eligible new solver')
    output_csv(dest/'manifest-status.csv',ledger)
    emit(dest/'gates.json', dict(execution=dict(native_gt='completed_pass', comparisons=48, point_native_arms_completed=12,
                  runtime_parity='completed_fail', runtime_parity_pairs_passed=0, runtime_parity_pairs=4,
                  same_binary_repeat_pairs_passed=2, same_binary_repeat_pairs=4, entire_protocol='blocked'),
                  mechanism=dict(support='offline archive only', local_recovery='not_evaluated', identifiability='not_evaluated'),
                  physical_promotion='not_evaluated', independent_confirmation='not_triggered', backend_alias=False,
                  change_default=False))
    bundle = dest/'native-receipts.zip'
    sources = {}
    for prefix, origin in [('preflight-evaluator',gt),('point-parity-blind',par),('endpoint-evaluator',ends)]:
        for f in origin.rglob('*'):
            if f.is_file() and f.suffix in {'.json','.csv'} and 'targets' not in f.relative_to(origin).parts:
                sources[prefix+'/'+f.relative_to(origin).as_posix()] = f
    hashes = {}
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for key,p in sorted(sources.items()):
            data = p.read_bytes()
            z.writestr(zipfile.ZipInfo(key), data, compress_type=zipfile.ZIP_DEFLATED)
            hashes[key]=sha(data)
    filenames = ('frozen-protocol.json','manifest-status.csv','gates.json','repeat-audit.csv','baseline-parity.csv',
                 'same-backend-parity.csv','initial-support.csv','historical-starts.json','historical-input-index.json',
                 'physical-errors.csv','paired-trials.csv','budget-checkpoints.csv','timing.csv','endpoint-images.csv')
    emit(dest/'evidence-index.json', dict(archive=bundle.name, archive_sha256=sha(bundle.read_bytes()), members=hashes,
         eol='LF canonicalization for machine-readable external tables',
         tables={f:sha((dest/f).read_bytes().replace(b'\r\n',b'\n')) for f in filenames},
         preview={'room-3319-gt-initial-final.png':sha((dest/'room-3319-gt-initial-final.png').read_bytes())}))
    verify(dest)


def verify(dest):
    spec=load(dest/'evidence-index.json')
    payload=(dest/spec['archive']).read_bytes()
    if sha(payload)!=spec['archive_sha256']:
        raise ValueError('Native archive hash mismatch')
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if sorted(z.namelist()) != sorted(spec['members']):
            raise ValueError('Native archive member list differs')
        for k, digest in spec['members'].items():
            if sha(z.read(k))!=digest:
                raise ValueError('Native receipt hash mismatch: '+k)
    for f, digest in spec['tables'].items():
        if sha((dest/f).read_bytes().replace(b'\r\n',b'\n'))!=digest:
            raise ValueError('Evidence table hash mismatch: '+f)
    for f, digest in spec['preview'].items():
        if sha((dest/f).read_bytes()) != digest:
            raise ValueError('Evidence preview hash mismatch: '+f)
    gate=load(dest/'gates.json')
    data=rows((dest/'manifest-status.csv').read_bytes())
    main=[r for r in data if r['stage']=='P0-A']
    if len(main)!=60 or any(r['status']!='blocked' for r in main) or gate['backend_alias']:
        raise ValueError('Status would overstate the implemented E37 stages')
    print(f"Verified {len(spec['members'])} native receipts and {len(spec['tables'])} external artifacts", flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--report',type=Path,default=REPORT)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    verify(args.report) if args.verify else package(args.work,args.report)
