"""Independent offline verification of E41-O deliverables.

Requires ONLY the git repository (Python 3.10+, NumPy, SciPy). No Unity, GPU, or .rgb cache required.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from itertools import permutations
from pathlib import Path

import numpy as np

from e41_base import (
    D,
    E39_D,
    E40_COMMIT,
    E40_D,
    GROUPS,
    KEYS,
    ROOT,
    SCENES,
    SEVERE_DELTA,
    SEVERE_RATIO,
    T,
    H,
    VIEWS,
    csv_rows_bytes,
    digest,
    is_severe,
    read,
    rig_to_f32,
    rows,
    sha,
    state_key,
    str_to_f32,
    tag,
)

PERM = np.array(list(permutations(range(7))), dtype=np.int64)
I7 = np.arange(7)


def same(a, b, atol=1e-9, rtol=1e-7) -> bool:
    if b in (None, ''):
        return a in (None, '')
    if isinstance(b, bool):
        return str(a) == str(b)
    if isinstance(b, (int, float, np.number)):
        if a in ('NA', '', None):
            return False
        return bool(np.isclose(float(a), float(b), atol=atol, rtol=rtol))
    return str(a) == str(b)


def independent_geo_scores(maps: dict[int, np.ndarray], gt_rig: list[dict], est_rig: list[dict],
                           fixed_perm: np.ndarray | None, noise: float) -> dict:
    """Completely independent 7! geometric matcher and per-lamp response scorer."""
    a = rig_to_f32(gt_rig).astype(np.float64)
    b = rig_to_f32(est_rig).astype(np.float64)
    dist = np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=2)
    max_d = dist[I7, PERM].max(axis=1)
    winners = PERM[max_d == max_d.min()]
    geo = winners[dist[I7, winners].sum(axis=1).argmin()]

    u, v, w = maps[3] + maps[4]
    g = np.diag(u)
    p = np.diag(v)
    diff = np.maximum(0.0, g[:, None] + p[None, :] - 2.0 * w)
    peak = int(np.argmax(g))
    rest = I7 != peak

    def calc(perm_arr):
        num = diff[I7, perm_arr]
        e_all = float(np.sqrt(num.sum() / g.sum())) if g.sum() > (3 * noise) ** 2 * 14 else None
        e_rest = float(np.sqrt(num[rest].sum() / g[rest].sum())) if g[rest].sum() > (3 * noise) ** 2 * 12 else None
        return e_all, e_rest

    e_dyn, r_dyn = calc(geo)
    e_fix, r_fix = calc(fixed_perm) if fixed_perm is not None else (None, None)
    return dict(
        geo=';'.join(str(x + 1) for x in geo),
        E_geo_dyn=e_dyn,
        E_rest_dyn=r_dyn,
        E_geo_fixR=e_fix,
        E_rest_fixR=r_fix,
    )


def verify_hashes_and_readonly() -> dict:
    # 1. E39 and E40 remain strictly read-only
    for folder in (E39_D, E40_D):
        for ln in (folder / 'hashes.txt').read_text(encoding='utf-8').splitlines():
            h, k = ln.split('  ', 1)
            assert digest(folder / k) == h, f'Modified read-only artifact: {folder.name}/{k}'

    # 2. E41 hashes.txt covers every file in docs/blackbox-e41-o/
    files = {}
    for ln in (D / 'hashes.txt').read_text(encoding='utf-8').splitlines():
        h, k = ln.split('  ', 1)
        p = D / k
        assert p.resolve().is_relative_to(D.resolve()) and digest(p) == h, f'Hash mismatch: {k}'
        files[k] = h
    actual_files = [p.relative_to(D).as_posix() for p in sorted(D.rglob('*')) if p.is_file() and p.name != 'hashes.txt']
    assert set(files) == set(actual_files), (set(files) ^ set(actual_files))

    # 3. Protocol and source index
    proto = read(D / 'protocol.json')
    assert proto['e40_commit'] == E40_COMMIT
    assert proto['default_policy'] == 'E31'
    for r in rows(D / 'source-index.csv'):
        p = ROOT / r['path']
        h = sha(p.read_bytes().replace(b'\r\n', b'\n'))
        assert h == r['sha256_lf'], r['path']
        if p.name in proto['sources']:
            assert proto['sources'][p.name] == h, p.name

    print(f'Verified read-only E39/E40, {len(files)} E41-O artifacts, and source index')
    return proto


def verify_events_and_controls():
    ret = {r['id']: r for r in rows(E40_D / 'returned.csv')}
    rebuilt = []
    with zipfile.ZipFile(E40_D / 'solver.zip') as z:
        for ph in ('p0', 'p1'):
            blob = z.read(ph + '/sealed.json')
            assert sha(blob) == read(E40_D / f'seal-{ph}.json')['sha256']
            for a in json.loads(blob)['results']:
                if a['method'] == 'AL7':
                    continue
                i = a['id']
                d = f'{ph}/solve/{i}/'
                scores = {int(r['cameras']): r for r in csv_rows_bytes(z.read(d + 'scores.csv'))}
                acc = []
                for r in csv_rows_bytes(z.read(d + 'trust-trials.csv')):
                    if r['accepted'] != '1':
                        continue
                    c = 12 + 3 * int(r['query'])
                    assert scores[c]['stage'] == 'lm_trial'
                    assert abs(float(scores[c]['F']) - float(r['F']) + float(r['actual'])) < 1e-8
                    acc.append(c)
                best = int(ret[i]['selected_cameras'])
                assert acc[-1] == int(ret[i]['last_cameras'])
                assert best == min(scores, key=lambda c: float(scores[c]['F']))
                for k_i, c in enumerate([12] + acc + [best]):
                    r = scores[c]
                    mat = str_to_f32(r['rig_xyzI'])
                    role = 'S0' if k_i == 0 else 'R' if k_i > len(acc) else 'L' if k_i == len(acc) else 'step'
                    sig = state_key(a['key'], a['material'], mat)
                    rebuilt.append((i, k_i, role, c, r['stage'], r['F'], sig, r['rig_xyzI']))

    ev_rows = rows(D / 'events.csv')
    assert len(ev_rows) == len(rebuilt) == 1482
    assert len({r['state'] for r in ev_rows}) == 1439
    assert len({r['state'] for r in ev_rows if r['role'] in ('S0', 'L', 'R')}) == 173
    for er, rb in zip(ev_rows, rebuilt, strict=True):
        assert (er['id'], int(er['k']), er['role'], int(er['cameras']),
                er['source'], er['F'], er['state'], er['rig_xyzI']) == rb

    # Rebuild controls.csv from E40 contrasts.csv
    contrasts = rows(E40_D / 'contrasts.csv')
    raw_c = [r for r in contrasts if r['metric'] == 'raw' and r['group'] in ('H-C', 'H-A', 'P1-C3', 'P1-H1')]
    s0_c = {(r['group'], r['key']): float(r['ref_value'])
            for r in contrasts if r['metric'] == 'S0_raw' and r['group'] in ('H-C', 'H-A', 'P1-C3', 'P1-H1')}
    sev_pairs = [r for r in raw_c if r['severe'] == 'True']
    ctrl_rows = rows(D / 'controls.csv')
    assert len(ctrl_rows) == len(sev_pairs) == 9
    for sp, cr in zip(sev_pairs, ctrl_rows, strict=True):
        cands = [r for r in raw_c if r['group'] == sp['group'] and r['scene'] == sp['scene'] and r['severe'] != 'True']
        best_c = min(cands, key=lambda r: (abs(s0_c[sp['group'], r['key']] - s0_c[sp['group'], sp['key']]), r['key']))
        assert cr['group'] == sp['group'] and cr['severe_key'] == sp['key'] and cr['control_key'] == best_c['key']

    print('Rebuilt and verified 1,482 events (1,439 states, 173 endpoints) and 9 matched controls')


def verify_endpoints_and_lvr(proto: dict):
    # Noise table
    noise_rows = rows(D / 'noise.csv')
    assert len(noise_rows) == 6 * 3 * 5 * 5  # 6 cases x 3 pairs x 5 views x 5 frame types = 450
    for ftype, lvl in proto['noise']['levels'].items():
        m_val = max(float(r['max_abs_l2']) for r in noise_rows if r['frame_type'] == ftype)
        assert same(lvl, max(1e-12, m_val))

    # Endpoint check table
    ep_rows = rows(D / 'endpoint-check.csv')
    assert len(ep_rows) == 216
    failed_ep = [r for r in ep_rows if r['reconciled'] != 'True']
    # All failed rows must be strictly documented in alchemist-c-coplanar-audit.csv with 3px coplanar proof
    if failed_ep:
        audit_rows = rows(D / 'alchemist-c-coplanar-audit.csv')
        assert len(audit_rows) == len(failed_ep)
        for r in failed_ep:
            assert r['scene'] == 'alchemist' and r['material'] == 'C'
            assert r['coplanar_3px_only'] == 'True' and float(r['max_rel_excl_3px']) == 0.0
            assert r['shot_passed'] == 'True' and r['F_match'] == 'True'

    # Independently verify S0/R against E40 transfer.csv
    e40_tr = {}
    for pref in ('', 'p1/'):
        for r in rows(E40_D / (pref + 'transfer.csv')):
            if r['fit'] == r['material']:
                e40_tr[r['id']] = r

    ep_map = {(r['id'], r['role']): r for r in ep_rows}
    for r in ep_rows:
        for vn in ('V3', 'V4'):
            v_calc = np.sqrt(float(r[f'{vn}_ss']) / float(r[f'{vn}_gt']))
            assert same(r[f'{vn}_raw'], v_calc)
        assert same(r['worst_raw'], max(float(r['V3_raw']), float(r['V4_raw'])))
        if r['role'] in ('S0', 'R'):
            e40_id = tag(r['phase'], r['key'], r['material'], 'S0') if r['role'] == 'S0' else r['id']
            tr = e40_tr[e40_id]
            assert abs(float(r['V3_raw']) - float(tr['V3'])) <= 1e-5 * max(1.0, float(tr['V3']))
            assert abs(float(r['V4_raw']) - float(tr['V4'])) <= 1e-5 * max(1.0, float(tr['V4']))

    # Independently verify last-vs-return.csv 4-combination table
    lvr_rows = rows(D / 'last-vs-return.csv')
    assert len(lvr_rows) == 48
    for r in lvr_rows:
        rL, rR = ep_map[r['ref_id'], 'L'], ep_map[r['ref_id'], 'R']
        tL, tR = ep_map[r['test_id'], 'L'], ep_map[r['test_id'], 'R']
        combos = [
            ('LL', float(rL['worst_raw']), float(tL['worst_raw'])),
            ('LR', float(rL['worst_raw']), float(tR['worst_raw'])),
            ('RL', float(rR['worst_raw']), float(tL['worst_raw'])),
            ('RR', float(rR['worst_raw']), float(tR['worst_raw'])),
        ]
        sevs = {}
        for cn, rv, tv in combos:
            assert same(r[f'{cn}_delta'], tv - rv)
            sev = is_severe(rv, tv)
            assert r[f'{cn}_severe'] == str(sev), (r['group'], r['key'], cn)
            sevs[cn] = sev
        assert r['already_at_LL'] == str(sevs['LL'])
        assert r['only_test_R_triggers'] == str((not sevs['LL']) and sevs['LR'])
        assert r['only_ref_R_triggers'] == str((not sevs['LL']) and sevs['RL'])
        assert r['joint_R_effect'] == str((not sevs['LL']) and (not sevs['LR']) and (not sevs['RL']) and sevs['RR'])

    print('Verified 450 noise checks, 216 endpoint reconciliations, and 48 4-combination (L/R) tables')


def verify_trajectories_and_crossings(proto: dict):
    traj = rows(D / 'trajectory.csv')
    assert len(traj) == 1482
    by_state = {}
    by_id_acc = {}
    by_id_R = {}

    for r in traj:
        assert r['shot_passed'] == 'True' and r['F_match'] == 'True'
        for vn in ('V0', 'T1', 'T2', 'V3', 'V4'):
            val = np.sqrt(float(r[f'{vn}_ss']) / float(r[f'{vn}_gt']))
            assert same(r[f'{vn}_raw'], val)
        assert same(r['worst_raw'], max(float(r['V3_raw']), float(r['V4_raw'])))
        # Deduplication invariant: same state -> identical measurements
        sig = r['state']
        vec_check = (r['V3_ss'], r['V4_ss'], r['F_sampled_display'])
        if sig in by_state:
            assert by_state[sig] == vec_check, sig
        else:
            by_state[sig] = vec_check
        if r['role'] == 'R':
            by_id_R[r['id']] = r
        else:
            by_id_acc.setdefault(r['id'], []).append(r)

    assert len(by_state) == 1439 and len(by_id_acc) == 72 and len(by_id_R) == 72

    # Independently recompute crossings on both axes
    tol = float(proto['noise']['tie'])
    cr_rows = rows(D / 'crossings.csv')
    assert len(cr_rows) == 48

    def indep_events(ref_seq, test_seq, axis_key, cast_fn):
        r_vals = [cast_fn(x[axis_key]) for x in ref_seq]
        t_vals = [cast_fn(x[axis_key]) for x in test_seq]
        grid = sorted(set(r_vals) | set(t_vals))
        ready = max(r_vals[0], t_vals[0])
        comp = []
        ri = ti = -1
        for t in grid:
            while ri + 1 < len(ref_seq) and r_vals[ri + 1] <= t:
                ri += 1
            while ti + 1 < len(test_seq) and t_vals[ti + 1] <= t:
                ti += 1
            if ri >= 0 and ti >= 0 and t >= ready:
                B = float(ref_seq[ri]['worst_raw'])
                W = float(test_seq[ti]['worst_raw'])
                comp.append((t, int(ref_seq[ri]['k']), int(test_seq[ti]['k']), B, W, is_severe(B, W)))
        flip = None
        for j in range(1, len(comp)):
            if comp[j - 1][4] <= comp[j - 1][3] + tol and comp[j][4] > comp[j][3] + tol:
                flip = comp[j][0]
                break
        first_s = next((c for c in comp if c[5]), None)
        sust = next((comp[j] for j in range(len(comp) - 1) if comp[j][5] and comp[j + 1][5]), None)
        rec = False
        if sust is not None:
            idx = comp.index(sust)
            rec = any(not comp[u][5] for u in range(idx + 2, len(comp)))
        final_seg = None
        if comp[-1][5]:
            u = len(comp) - 1
            while u > 0 and comp[u - 1][5]:
                u -= 1
            final_seg = comp[u][0]
        return flip, first_s, sust, rec, final_seg, comp[-1][5]

    for cr in cr_rows:
        ref_seq = sorted(by_id_acc[cr['ref_id']], key=lambda x: int(x['k']))
        test_seq = sorted(by_id_acc[cr['test_id']], key=lambda x: int(x['k']))
        fl_c, fs_c, su_c, rec_c, fseg_c, ll_sev = indep_events(ref_seq, test_seq, 'cameras_net', int)
        fl_s, fs_s, su_s, _, fseg_s, _ = indep_events(ref_seq, test_seq, 'billed_s', float)
        assert same(cr['rank_flip_cam'], fl_c if fl_c is not None else 'NA')
        assert same(cr['rank_flip_s'], fl_s if fl_s is not None else 'NA')
        assert same(cr['first_severe_cam'], fs_c[0] if fs_c else 'NA')
        assert same(cr['first_severe_s'], fs_s[0] if fs_s else 'NA')
        assert same(cr['sustained_severe_cam'], su_c[0] if su_c else 'NA')
        assert same(cr['sustained_severe_s'], su_s[0] if su_s else 'NA')
        assert same(cr['recovered_after_sustained_cam'], rec_c if su_c else 'NA')
        assert same(cr['final_severe_seg_start_cam'], fseg_c if fseg_c is not None else 'NA')
        assert same(cr['final_severe_seg_start_s'], fseg_s if fseg_s is not None else 'NA')
        assert cr['LL_severe'] == str(ll_sev)
        r_sev = is_severe(float(by_id_R[cr['ref_id']]['worst_raw']), float(by_id_R[cr['test_id']]['worst_raw']))
        assert cr['RR_severe'] == str(r_sev)

    print('Verified 1,482 trajectory rows (1,439 deduplicated states) and all 48 dual-axis crossings')


def verify_p2_and_receipts(proto: dict):
    # 1. Independently recompute P2 per-lamp shares & E_geo_dyn / E_geo_fixR from p2-gram.csv
    with zipfile.ZipFile(E40_D / 'evaluation.zip') as ev:
        gt_rigs = json.loads(ev.read('rigs.json'))
    ev_rigs = {r['state']: str_to_f32(r['rig_xyzI']) for r in rows(D / 'events.csv')}

    def mat_to_rig(a):
        return [dict(p=dict(x=float(x[0]), y=float(x[1]), z=float(x[2])), intensity=float(x[3])) for x in a]

    grams = {}
    for r in rows(D / 'p2-gram.csv'):
        grams.setdefault(r['state'], {})[int(r['view'])] = np.array([json.loads(r[k]) for k in ('gg', 'pp', 'gp')], dtype=np.float64)

    noise_resp = float(proto['noise']['levels']['response'])
    lamp_rows = rows(D / 'lamp-response.csv')
    assert len(lamp_rows) > 0 and len(lamp_rows) % 7 == 0

    # Group lamp rows by (pair_index, pair_role, arm, timepoint)
    grouped = {}
    for r in lamp_rows:
        grouped.setdefault((r['pair_index'], r['pair_role'], r['arm'], r['timepoint']), []).append(r)

    for (pi, prole, arm, tp), slots_rows in grouped.items():
        assert len(slots_rows) == 7
        s0 = slots_rows[0]
        sig = s0['state']
        maps = grams[sig]
        fix_perm = np.array([int(x) - 1 for x in s0['geo_perm_R'].split(';')], dtype=np.int64)
        sc = independent_geo_scores(maps, gt_rigs[s0['key']]['rig'], mat_to_rig(ev_rigs[sig]), fix_perm, noise_resp)
        assert s0['geo_perm_dyn'] == sc['geo']
        assert same(s0['E_geo_dyn'], sc['E_geo_dyn'])
        assert same(s0['E_rest_dyn'], sc['E_rest_dyn'])
        assert same(s0['E_geo_fixR'], sc['E_geo_fixR'])
        assert same(s0['E_rest_fixR'], sc['E_rest_fixR'])
        # Check per-view energy shares sum to 1 and match diag(pp)
        for v, col in ((0, 'V0_share'), (5, 'T1_share'), (6, 'T2_share'), (3, 'V3_share'), (4, 'V4_share')):
            pp = np.maximum(np.diag(maps[v][1]), 0.0)
            sh = pp / pp.sum() if pp.sum() > 0 else np.zeros(7)
            for j, sr in enumerate(sorted(slots_rows, key=lambda x: int(x['slot']))):
                assert same(sr[col], sh[j])

    # 2. Coverage, material replay, costs, examples, receipts.zip
    cov = rows(D / 'coverage.csv')
    assert len(cov) == 18
    mr = rows(D / 'material-replay.csv')
    assert len(mr) > 0 and len(mr) % 3 == 0
    for r in mr:
        assert r['severe'] == str(is_severe(float(r['ref_worst']), float(r['test_worst'])))
    costs = rows(D / 'cost.csv')
    assert costs[-1]['category'] == 'TOTAL' and int(costs[-1]['total_images']) > 0

    with zipfile.ZipFile(D / 'receipts.zip') as z:
        assert z.testzip() is None
        atlas_checked = 0
        for name in z.namelist():
            data = z.read(name)
            assert b':\\' not in data and b'Users/' not in data, name
            if name.endswith('/atlas.txt'):
                lines = data.decode('utf-8').splitlines()
                sigs = [ln.split(' ', 1)[1] for ln in lines]
                assert len(set(sigs)) == 1 and all(v.split('|')[0] == '1;2;3;4;5;6;7' for v in sigs[0].split('/')), name
                atlas_checked += 1
        assert atlas_checked >= 1439

    ex_pngs = sorted((D / 'examples').glob('*.png'))
    assert len(ex_pngs) >= 11, [p.name for p in ex_pngs]
    print(f'Verified {len(grouped)} P2 lamp-response bundles, 18 coverage records, {len(mr)} material-replay records, '
          f'{atlas_checked} archived atlas receipts, and {len(ex_pngs)} PNG plates')


def verify():
    proto = verify_hashes_and_readonly()
    verify_events_and_controls()
    verify_endpoints_and_lvr(proto)
    verify_trajectories_and_crossings(proto)
    verify_p2_and_receipts(proto)
    print('ALL E41-O INDEPENDENT VERIFICATIONS PASSED')


if __name__ == '__main__':
    verify()
