"""E42-O Native Unity Held-Out Evaluator & E40 Gate Verification."""
import csv
import json
import mmap
import os
import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from e39_host import PROFILES
from e39_metrics import data, frame, mat
from e40_base import E, H, R, ROOT, T, read
from e40_metrics import edit
from e40_solve import P, host, overlay, staged
from e42_solver import DEFAULT_WORK, rig_to_arr


def raw_rel(x, y):
    diff = x.astype(float) - y
    d = y.astype(float)
    a, b = (diff * diff).sum(), (d * d).sum()
    return float(np.sqrt(a / b)) if b > 0 else None


def check_and_project_legal(solutions_by_scene, eval_dir):
    work = Path(eval_dir) / 'physics_check'
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    with staged(P, overlay()):
        for s, items in solutions_by_scene.items():
            lo = np.array(PROFILES[s][1], dtype=np.float32)
            hi = np.array(PROFILES[s][2], dtype=np.float32)
            swork = work / f'{s}-{int(time.time())}'
            swork.mkdir(parents=True, exist_ok=True)
            ack = swork / s / 'live' / 'physics.bin'
            status = []

            def launch():
                try:
                    host.jobs(swork, s, 'physics39', [host.cfg(s, 'live')])
                except BaseException as e:
                    status.append(e)

            th = threading.Thread(target=launch)
            th.start()
            t0 = time.monotonic()
            while not (ack.exists() and ack.stat().st_size >= 128):
                if not th.is_alive() or time.monotonic() - t0 > 180:
                    raise RuntimeError(f'physics39 failed: {status}')
                time.sleep(0.01)
            time.sleep(0.25)
            try:
                with ack.open('r+b') as f, mmap.mmap(f.fileno(), 128) as ch:
                    while ch[0] != 1:
                        if not th.is_alive():
                            raise RuntimeError(f'physics39 exited early: {status}')
                        time.sleep(0.001)

                    def check7(pts7):
                        ch[8:92] = np.asarray(pts7, dtype='<f4').tobytes()
                        ch[0:4] = struct.pack('<i', 2)
                        while ch[0] != 1:
                            if not th.is_alive():
                                raise RuntimeError(f'physics39 exited during check: {status}')
                            time.sleep(0.0005)
                        mask = ch[4]
                        return [bool(mask & (1 << i)) for i in range(7)]

                    for key_mat, rec in items:
                        pts = np.array([[l['p']['x'], l['p']['y'], l['p']['z']] for l in rec['rig']], dtype=np.float32)
                        pts = np.clip(pts, lo + 1e-4, hi - 1e-4)
                        ok = check7(pts)
                        n_proj, max_shift = 0, 0.0
                        for idx in range(7):
                            if ok[idx]:
                                continue
                            orig = pts[idx].copy()
                            found = False
                            for rad in [0.05, 0.10, 0.15, 0.22, 0.30, 0.45, 0.65, 1.0]:
                                for _ in range(4):
                                    dirs = rng.normal(size=(7, 3)).astype(np.float32)
                                    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
                                    cands = np.clip(orig[None] + rad * dirs, lo + 1e-4, hi - 1e-4)
                                    m = check7(cands)
                                    if any(m):
                                        pts[idx] = cands[m.index(True)]
                                        max_shift = max(max_shift, float(np.linalg.norm(pts[idx] - orig)))
                                        n_proj += 1
                                        found = True
                                        break
                                if found:
                                    break
                            if not found:
                                raise RuntimeError(f'Could not project lamp {idx} of {key_mat}')
                        assert all(check7(pts))
                        for idx in range(7):
                            rec['rig'][idx]['p'] = {'x': float(pts[idx, 0]), 'y': float(pts[idx, 1]), 'z': float(pts[idx, 2])}
                        rec['collider_projected'] = n_proj
                        rec['collider_max_shift_cm'] = max_shift * 100.0
                    ch[:4] = struct.pack('<i', 3)
            finally:
                th.join()
            if status:
                raise status[0]


def evaluate_in_unity(sol_path, eval_dir=None, tag='e42'):
    os.chdir(ROOT)
    sols = json.loads(Path(sol_path).read_text())
    eval_dir = Path(eval_dir) if eval_dir else (DEFAULT_WORK / 'unity_eval')
    gt = read(E / 'rigs.json')
    noise = read(R / 'noise.json')['levels']['response']

    by_scene = {}
    for km, rec in sols.items():
        by_scene.setdefault(km.split('-')[0], []).append((km, rec))
    check_and_project_legal(by_scene, eval_dir)

    run_root = eval_dir / f'{tag}-{int(time.time())}'
    run_root.mkdir(parents=True, exist_ok=True)
    with staged(P, overlay()):
        for mat_c in ['A', 'C']:
            tasks = [
                host.cfg(km.split('-')[0], km, mat_c, T + H, rig=rec['rig'], x_edits=True)
                for km, rec in sols.items() if km.endswith('-' + mat_c)
            ]
            if tasks:
                host.jobs(run_root, f'render-{mat_c}', 'x-render', tasks)

    results = {}
    for km, rec in sorted(sols.items()):
        k, mat_c = km.rsplit('-', 1)
        d = run_root / f'render-{mat_c}' / km
        ref = E / f'p0-{mat_c}' / k
        assert (d / 'complete').exists() and not (d / 'failure.txt').exists(), f'Render failed: {d}'
        f_est, f_gt = frame(d, 'full'), frame(ref, 'full')
        v3_raw, v4_raw = raw_rel(f_est[-2], f_gt[-2]), raw_rel(f_est[-1], f_gt[-1])
        _, r_est = data(d)
        _, r_gt = data(ref)
        maps = {v: mat(r_gt[:, j], r_est[:, j]) for j, v in enumerate(T + H)}
        row, _, _ = edit(maps, {'id': km, 'key': k, 'material': mat_c}, gt[k]['rig'], rec['rig'], noise)

        est_arr, gt_arr = rig_to_arr(rec['rig']), rig_to_arr(gt[k]['rig'])
        c_mat = np.linalg.norm(est_arr[:, None, :3] - gt_arr[None, :, :3], axis=-1)
        ri, ci = linear_sum_assignment(c_mat)
        n5 = int(sum(1 for r_i, c_i in zip(ri, ci) if c_mat[r_i, c_i] <= 0.05 and abs(est_arr[r_i, 3] - gt_arr[c_i, 3]) / gt_arr[c_i, 3] <= 0.05))
        results[km] = dict(
            E_geo=row['E_geo'], E_rest=row['E_rest'], raw=max(v3_raw, v4_raw),
            V3=v3_raw, V4=v4_raw, d_max=row['d_max'], d_mean=float(c_mat[ri, ci].mean()),
            n_5cm_5pct=n5, seconds=rec['seconds'], proj=rec['collider_projected'],
        )
    (run_root / 'summary.json').write_text(json.dumps(results, indent=2))
    return results, run_root


def compute_e40_gates(results):
    e40_rows = {}
    with (ROOT / 'docs/blackbox-e40-o/paired-60.csv').open() as f:
        for r in csv.DictReader(f):
            e40_rows[r['id']] = r

    gates = {}
    for mat_c in ['A', 'C']:
        keys_m = sorted([km.rsplit('-', 1)[0] for km in results if km.endswith('-' + mat_c)])
        baselines = ['C3', 'H1', 'AL7'] if mat_c == 'A' else ['C3', 'H1']
        for base in baselines:
            eg_g, er_g, rw_g, new_eg, ref_eg, new_dm, ref_dm = [], [], [], [], [], [], []
            w_eg = w_er = w_rw = severe = 0
            for k in keys_m:
                er = e40_rows[f'p0-{k}-{mat_c}-{base}']
                nr = results[f'{k}-{mat_c}']
                re, rr, rw, rd = float(er['E_geo']), float(er['E_rest']), float(er['raw']), float(er['d_max'])
                ne, nre, nw, nd = nr['E_geo'], nr['E_rest'], nr['raw'], nr['d_max']
                ref_eg.append(re); new_eg.append(ne); ref_dm.append(rd); new_dm.append(nd)
                eg_g.append(1.0 - ne / re); er_g.append(1.0 - nre / rr); rw_g.append(1.0 - nw / rw)
                w_eg += int(ne < re); w_er += int(nre < rr); w_rw += int(nw < rw)
                severe += int(nw > 1.25 * rw and (nw - rw) > 0.005)
            med_eg = float(np.median(eg_g))
            med_er = float(np.median(er_g))
            med_rw = float(np.median(rw_g))
            passed = (w_eg >= 9) and (med_eg >= 0.15) and (med_er >= 0.0) and (severe == 0)
            gates[f'{mat_c}_vs_{base}'] = dict(
                n=len(keys_m), E_geo_wins=w_eg, E_geo_med_gain=med_eg,
                E_geo_ref_med=float(np.median(ref_eg)), E_geo_new_med=float(np.median(new_eg)),
                E_rest_wins=w_er, E_rest_med_gain=med_er,
                Raw_wins=w_rw, Raw_med_gain=med_rw, severe_regressions=severe,
                d_max_ref_med=float(np.median(ref_dm)), d_max_new_med=float(np.median(new_dm)),
                all_e40_gates_passed=passed,
            )
    return gates


if __name__ == '__main__':
    res, root = evaluate_in_unity(sys.argv[1], tag=sys.argv[2] if len(sys.argv) > 2 else 'e42')
    print(json.dumps(compute_e40_gates(res), indent=2))
