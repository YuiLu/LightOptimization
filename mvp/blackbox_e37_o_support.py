"""E37-O Point support audit and frozen historical starts (no online optimizer)."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from blackbox_e37_o_preflight import CANDIDATE, L0, PUBLISH, U0, git, sha, write_frozen

CASES = {
    'room256-3319': ('room', 3319, 256, True),
    'room256-3301': ('room', 3301, 256, False),
    'room256-3337': ('room', 3337, 256, False),
    'complex512-3301': ('complex', 3301, 512, True),
    'complex512-3337': ('complex', 3337, 512, True),
    'complex512-3359': ('complex', 3359, 512, True),
}


def xyz(lamp):
    return [lamp['p'][k] for k in 'xyz']


def rig_f32(rig):
    return np.array([xyz(lamp) + [lamp['intensity']] for lamp in rig], dtype='<f4')


def pose_hash(rig):
    return sha(rig_f32(rig).tobytes(order='C'))


def distances(truth, pool):
    a, b = (np.asarray(x, dtype='<f4').astype(np.float64) for x in (truth, pool))
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 3 or b.shape[1] != 3:
        raise ValueError('Expected finite XYZ triples')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-finite positions')
    return np.linalg.norm(a[:, None] - b[None], axis=2)


def assignment(costs):
    if costs.shape[0] > costs.shape[1]:
        return None
    try:
        r, c = linear_sum_assignment(costs)
    except ValueError:
        return None
    if len(r) != costs.shape[0] or not np.isfinite(costs[r, c]).all():
        return None
    return c


def match_bottleneck(d):
    """Minimize largest distance, then total distance, then tuple of stable IDs."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 2 or not d.size or not np.isfinite(d).all() or (d < 0).any() or d.shape[0] > d.shape[1]:
        raise ValueError('Expected a finite K-by-N distance matrix with 0 < K <= N')
    values = np.unique(d)
    lo, hi = 0, len(values)-1
    while lo < hi:
        mid = (lo + hi) // 2
        if assignment(np.where(d <= values[mid], d, np.inf)) is None:
            lo = mid + 1
        else:
            hi = mid
    remaining = list(range(d.shape[1]))
    chosen = []
    admissible = np.where(d <= values[lo], d, np.inf)
    for i in range(d.shape[0]):
        sub = admissible[i:, remaining]
        one = assignment(sub)
        best = float(np.sum(sub[np.arange(len(one)), one]))
        # The best solution itself is necessarily feasible. Only look for lexicographically smaller IDs.
        stop = remaining[one[0]]
        pick = stop
        for j in range(one[0]):
            if not np.isfinite(sub[0, j]):
                continue
            tail = np.delete(sub[1:], j, axis=1)
            fill = assignment(tail)
            if fill is not None and abs(float(sub[0, j] + tail[np.arange(len(fill)), fill].sum()) - best) <= 4*np.spacing(best):
                pick = remaining[j]
                break
        chosen.append(pick)
        remaining.remove(pick)
    return chosen, d[np.arange(d.shape[0]), chosen]


def joint_count(truth, estimate, cm=5., relative=.05):
    """Maximum cardinality under BOTH physical limits, with unique lamp matches."""
    d = distances([xyz(l) for l in truth], [xyz(l) for l in estimate])
    a, b = [rig_f32(r).astype(np.float64)[:, 3] for r in (truth, estimate)]
    if min(a.min(), b.min()) <= 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid native intensity')
    p = np.abs(b[None, :] - a[:, None]) / a[:, None]
    compatible = (100*d <= cm) & (p <= relative)
    real = np.where(compatible, 0., 2.)
    i, j = linear_sum_assignment(np.column_stack([real, np.ones((len(a), len(a)))]))
    return sum(1 for x, y in zip(i, j, strict=True) if y < len(b) and compatible[x, y])


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def published_arc(name):
    meta = json.loads(git('show', f'{CANDIDATE}:{PUBLISH}/manifest.json'))['archives'][name]
    data = git('show', f'{CANDIDATE}:{PUBLISH}/{name}')
    if len(data) != meta['bytes'] or sha(data) != meta['sha256']:
        raise ValueError(f'Candidate published archive does not match index: {name}')
    return zipfile.ZipFile(io.BytesIO(data)), meta['sha256']


def audit(output):
    z, archive_sha = published_arc('native-receipts.zip')
    b, blind_sha = published_arc('optimizer-blind-handoff.zip')
    e, evaluator_sha = published_arc('independent-evaluator.zip')
    audits, states, cases = [], {}, {}
    consumed = {}
    with z, b, e:
        def member(arc, key):
            data = arc.read(key)
            consumed[key] = sha(data)
            return data
        truth = json.loads(member(e, 'gt.json'))
        starts = {x['id']: x for x in json.loads(member(b, 'l0-replay.json'))['tasks']}
        for key, (scene, seed, size, archived) in CASES.items():
            case = f'e33-{scene}-seven'
            gt = truth[case]
            cases[key] = dict(scene=scene, gt=case, seed=seed, count=size, natural=True,
                              source='E36-C retained native dictionary and A0' if archived else
                              'new U256 via frozen E36-C FreeSequence, native S0; no oracle positions',
                              gt_rig_sha256=pose_hash(gt), train=[0], held_out=[3, 4])
            if not archived:
                continue
            pool = rows(member(z, f'dictionaries/A-dictionaries/{key}/pool.csv'))
            if len(pool) != size or [int(r['index']) for r in pool] != list(range(size)):
                raise ValueError(f'Bad candidate pool indexing: {key}')
            position = np.array([[float(r[k]) for k in 'xyz'] for r in pool], dtype='<f4')
            if len(np.unique(position, axis=0)) != len(position):
                raise ValueError(f'Duplicate native XYZ centers: {key}')
            start = starts[f'{key}-A0']
            if (start['seed'], start['case_id'], start['views'], start['k']) != (seed, case, [0], 7):
                raise ValueError(f'S0 identity does not match frozen pool: {key}')
            s0 = start['rig']
            slots = [np.flatnonzero((position == p).all(axis=1)).item() for p in rig_f32(s0)[:, :3]]
            if len(slots) != 7 or len(set(slots)) != 7:
                raise ValueError(f'S0 is not a unique selection: {key}')
            distance = distances([xyz(l) for l in gt], position)
            n2_ids, n2_dist = match_bottleneck(distance)
            # Physical index order for N4 is the same as N3, regardless of the diagnostic matching.
            columns = np.argsort(slots)
            ordered_ids = np.asarray(slots)[columns]
            selected, n4_dist = match_bottleneck(distance[:, ordered_ids])
            matched_slots = columns[selected]
            n2 = [{'p': dict(zip('xyz', map(float, position[j]), strict=True)), 'intensity': gt[i]['intensity']}
                  for i, j in enumerate(n2_ids)]
            n4 = [{**l} for l in s0]
            for i, j in enumerate(matched_slots):
                n4[j]['intensity'] = gt[i]['intensity']
            states[key] = {'N2': n2, 'N3': s0, 'N4': n4, 'pool_native_f32': position.tolist(),
                           'selected_ids': slots, 'target_sha256': start['target_hash']}
            for group, ids, per_lamp, rig in (('N2', n2_ids, n2_dist, n2),
                                               ('N3', np.asarray(slots)[matched_slots], n4_dist, s0),
                                               ('N4', np.asarray(slots)[matched_slots], n4_dist, n4)):
                audits.append(dict(case=key, scene=scene, seed=seed, natural_pool=size, start=group,
                                   gt_rig_sha256=pose_hash(gt), rig_sha256=pose_hash(rig),
                                   target_sha256=start['target_hash'],
                                   bottleneck_cm=100*float(per_lamp.max()),
                                   median_cm=100*float(np.median(per_lamp)),
                                   matched_original_ids=';'.join(map(str, ids)),
                                   per_gt_cm=';'.join(format(100*d, '.17g') for d in per_lamp),
                                   main_joint_count=joint_count(gt, rig),
                                   strict_joint_count=joint_count(gt, rig, .5, .01)))
    output.mkdir(parents=True, exist_ok=True)
    write_frozen(output/'historical-starts.json', states)
    write_frozen(output/'historical-input-index.json', dict(cases=cases, reference=CANDIDATE,
        archives={'native-receipts.zip':archive_sha, 'optimizer-blind-handoff.zip':blind_sha,
                  'independent-evaluator.zip':evaluator_sha}, consumed=consumed))
    with (output/'initial-support.csv').open('w', newline='', encoding='utf-8') as f:
        table = csv.DictWriter(f, fieldnames=list(audits[0]))
        table.writeheader()
        table.writerows(audits)
    return audits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    audit(parser.parse_args().output)
