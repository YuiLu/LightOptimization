"""Package or verify P0-R repair evidence separately from the original ledger."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

from blackbox_e37_o_first_model import csv_out
from blackbox_e37_o_point_parity import POINT_FAIL, POINT_PASS, compare_results
from blackbox_e37_o_preflight import ROOT, WORK, sha
from blackbox_e37_o_report import emit, evaluate, load, truth_catalog
from blackbox_e37_o_slot_parity import verified_prefix
from blackbox_e37_o_support import rows

DEST = ROOT/'docs/blackbox-e37-o/p0-r-repair'
POINT_RUNS = ('O0','O0-repeat','O1')
TABLES = {
    'unmodified-w4.csv': 'p0r-first-model/summary-w4.csv',
    'unmodified-w1.csv': 'p0r-first-model/summary-w1.csv',
    'aligned-first-model.csv': 'p0r-aligned-first-model/summary-w4.csv',
    'aligned-point-parity.csv': 'p0r-aligned-point/aligned-parity.csv',
    'aligned-point-retakes.csv': 'p0r-aligned-endpoints/endpoint-images.csv',
    'spot-parity.csv': 'p0r-spot/spot-parity.csv',
    'spot-gt.csv': 'p0r-spot/spot-gt.csv',
}
TRACE_FILES = {'frames.csv','first-center.csv','first-model.csv','first-columns.csv','slot-calibration.txt',
               'result.json','capture.json','scene.json','draws.csv','scores.csv','trust-trials.csv','complete'}
SPOT_FILES = {'result.json','scene.json','frozen-render-inputs.json','observation-cameras.csv','layout-audit.csv',
              'physical-probes.csv','branch-trace.csv','budget-queries.csv','budget-candidates.csv','e37-center.txt',
              'e37-columns.txt','e37-model.txt','e37-gt-log.csv','e32-target-repeat.csv','view-metrics.csv'}


def point_results(dest):
    p = WORK/'p0r-aligned-point'
    q = load(p/'protocol.json')
    ref = load(WORK/'point-parity-blind/protocol.json')
    dataset = tuple(q['tasks'])
    if dataset != tuple(ref['tasks']) or q['budget_s'] != 300:
        raise ValueError('Paired repair changed frozen inputs')
    parity = [dict(pair=f'O0/{tag}', **row) for tag in ('O0-repeat','O1') for row in
              compare_results(p/'O0',p/tag,dataset,ref['history'])]
    if any(r['status'] != 'completed_pass' for r in parity):
        raise ValueError('Aligned Point parity still failing')
    gt = truth_catalog()
    trials, ticks = [], []
    for tag in POINT_RUNS:
        for task in dataset:
            folder = p/tag/task['id']
            r = load(folder/'result.json')
            rec = rows((folder/'draws.csv').read_bytes())
            cal = [x for x in rec if x['stage']=='e37_visible_order_calibration']
            if len(cal)!=1 or cal[0]['group_cameras']!='1' or cal[0]['shadow']!='None':
                raise ValueError('Missing accounted native calibration')
            if sum(int(x['group_cameras']) for x in rec) != r['total_cameras']:
                raise ValueError('Invalid native calibration cost')
            n = task['k']
            truth = gt[task['case_id']]
            a, b = (evaluate(truth,r[k]) for k in ('initial','final'))
            phys = b['match_count']==n
            trial = dict(case=task['id'],backend=tag, outcome='physical_recovery' if phys and a['match_count']<n else
                         'initial_pass_retained' if phys else 'descent_no_recovery' if r['final_F']<r['initial_F'] else 'no_descent',
                         initial_joint=a['match_count'],final_joint=b['match_count'],final_strict_joint=b['strict_match_count'],
                         initial_bottleneck_cm=max(a['position_cm']),final_bottleneck_cm=max(b['position_cm']),
                         final_max_rel_I=max(b['relative_I']),initial_F=r['initial_F'],final_F=r['final_F'],
                         stop=r['stop'],budget_s=300,optimize_s=r['lm_time'],total_s=r['total_time'],
                         lm_images=r['lm_cameras'],total_images=r['total_cameras'],calibration_images=1,
                         calibration_s=float(cal[0]['group_s']))
            trials.append(trial)
            incumbents = [x for x in rows((folder/'scores.csv').read_bytes()) if x['new_incumbent']=='1']
            init = r['setup_time']+r['candidate_time']
            for t in (60,120,300):
                reached = r['lm_time']>=t
                segment = [x for x in incumbents if float(x['elapsed_s'])-init<=t]
                ticks.append(dict(case=task['id'],backend=tag,checkpoint_s=t,
                                  status='reached' if reached else 'not_reached_early_stop',
                                  incumbent_F=segment[-1]['F'] if segment and reached else '',
                                  terminal_carry_forward_F='' if reached else r['final_F']))
    csv_out(dest/'aligned-point-trials.csv',trials)
    csv_out(dest/'aligned-point-checkpoints.csv',ticks)
    return trials


def spot_checkpoints(dest):
    base = WORK/'p0r-spot'
    protocol = load(base/'protocol.json')
    records = []
    for backend in ('O0','O1'):
        for case in protocol['cases']:
            part = base/backend/'arms'/case
            receipt = load(part/'result.json')
            candidates = rows((part/'budget-candidates.csv').read_bytes())
            for t in (60,120,300):
                reached = receipt['optimizationSeconds']>=t
                eligible = [x for x in candidates if x['eligible']=='1' and x['legal']=='1' and float(x['completed_s'])<=t]
                best = min(eligible,key=lambda x:float(x['f']),default=None)
                records.append(dict(case=case,backend=backend,checkpoint_s=t,
                                    status='reached' if reached else 'not_reached_early_stop',
                                    incumbent_F=best['f'] if reached and best is not None else '',
                                    terminal_carry_forward_F='' if reached else receipt['loss']))
    csv_out(dest/'spot-checkpoints.csv',records)

def files():
    for name in ('p0r-first-model','p0r-aligned-first-model','p0r-aligned-point','p0r-aligned-endpoints','p0r-spot'):
        base = WORK/name
        yield base/'protocol.json'
        if name=='p0r-spot':
            for tag in ('O0','O1'):
                part = base/tag
                for f in ('job.json','process.json'):
                    yield part/f
                for case in sorted((part/'arms').iterdir()):
                    for f in sorted(SPOT_FILES):
                        path=case/f
                        if path.is_file():
                            yield path
        else:
            yield from sorted(base.glob('binary-*.json'))
            yield from sorted(base.glob('frames-w*.csv'))
            for p in sorted(base.iterdir()):
                if p.is_dir() and p.name!='targets':
                    for case in sorted(p.iterdir()):
                        for f in sorted(TRACE_FILES):
                            path=case/f
                            if path.is_file():
                                yield path


def package(dest):
    dest.mkdir(parents=True,exist_ok=True)
    for table, src in TABLES.items():
        (dest/table).write_bytes((WORK/src).read_bytes())
    point_results(dest)
    spot_checkpoints(dest)
    archive = dest/'repair-receipts.zip'
    hashes = {}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in files():
            key = path.relative_to(WORK).as_posix()
            blob = path.read_bytes()
            z.writestr(zipfile.ZipInfo(key),blob,compress_type=zipfile.ZIP_DEFLATED)
            hashes[key] = sha(blob)
    tables = [*TABLES,'aligned-point-trials.csv','aligned-point-checkpoints.csv','spot-checkpoints.csv']
    emit(dest/'evidence-index.json',dict(archive=archive.name,sha256=sha(archive.read_bytes()),members=hashes,
                                        tables={n:sha((dest/n).read_bytes().replace(b'\r\n',b'\n')) for n in tables}))
    verify(dest)


def verify(dest):
    m = load(dest/'evidence-index.json')
    blob = dest/m['archive']
    if sha(blob.read_bytes()) != m['sha256']:
        raise ValueError('Evidence archive changed')
    with zipfile.ZipFile(blob) as z:
        if set(z.namelist()) != set(m['members']) or len(z.namelist()) != len(m['members']):
            raise ValueError('Unexpected or duplicate repair evidence')
        for n,h in m['members'].items():
            if sha(z.read(n))!=h:
                raise ValueError(f'Bad evidence: {n}')
    for n,h in m['tables'].items():
        if sha((dest/n).read_bytes().replace(b'\r\n',b'\n'))!=h:
            raise ValueError(f'Bad table: {n}')
    pref = rows((dest/'aligned-first-model.csv').read_bytes())
    pairs = rows((dest/'aligned-point-parity.csv').read_bytes())
    if not verified_prefix(pref) or len(pairs)!=8 or any(r['status']!='completed_pass' for r in pairs):
        raise ValueError('Incomplete or invalid aligned native comparisons')
    endpoints = rows((dest/'aligned-point-retakes.csv').read_bytes())
    expected = {(a,b,s,v) for a in (*POINT_PASS,*POINT_FAIL) for b in POINT_RUNS for s in ('initial','final') for v in ('0','3','4')}
    if len(endpoints)!=len(expected) or {(r['case'],r['backend'],r['state'],r['view']) for r in endpoints}!=expected:
        raise ValueError('Missing independent native endpoint retake')
    if len(rows((dest/'spot-parity.csv').read_bytes()))!=2 or len(rows((dest/'spot-gt.csv').read_bytes()))!=12:
        raise ValueError('Incomplete two-case Spot C3-A ledger')
    print(f'Verified repair: {len(m["members"])} native receipts, {len(m["tables"])} tables, 8 Point pairs, 2 Spot pairs.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--dest',type=Path,default=DEST)
    a = p.parse_args()
    (verify if a.verify else package)(a.dest)


if __name__=='__main__':
    main()
