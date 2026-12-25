"""E41-O P1: Dual-arm stepwise trajectory replay (core 8 -> core 9 -> all 1,439 states)
and crossing event extraction on both cameras and billed-seconds axes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from e41_base import (
    D,
    E40_D,
    E40_W,
    H,
    N,
    SCENES,
    T,
    VIEWS,
    W,
    all_comparisons,
    is_severe,
    load_train_samples,
    now,
    out,
    read,
    read_frame_5,
    rows,
    save,
)
from e41_native import render_states, verify_shot
from e41_p0 import compute_state_metrics, load_e40_gt_full, load_e40_train_target


def capture_and_score_all_states(stages: tuple[str, ...] = ('p0', 'p1_core8', 'p1_core9_extra', 'p1_rest')) -> tuple[dict, dict]:
    """Capture all unique states in incremental non-overlapping stages and compute metrics."""
    manifest = read(W / 'manifest.json')
    states = read(W / 'states.json')
    noise_info = read(W / 'noise.json')
    noise_full = float(noise_info['levels']['full'])

    # Map stage name to directory tag prefix
    stage_prefix = {
        'p0': 'p0',
        'p1_core8': 'p1c8',
        'p1_core9_extra': 'p1c9',
        'p1_rest': 'p1rest',
    }

    state_dirs: dict[str, Path] = {}
    for st_name in stages:
        items = [st for st in states.values() if st['stage'] == st_name]
        print(f'[{now()}] Stage {st_name}: {len(items)} unique states', flush=True)
        dirs = render_states(W / 'states', stage_prefix[st_name], items, x_edits=False, chunk_size=80)
        state_dirs.update(dirs)

    # Load existing cached metrics if available to avoid redundant recomputation
    cache_path = W / 'state-metrics.json'
    cached = read(cache_path) if cache_path.is_file() else {}
    cached_checks = cached.get('checks', {})
    cached_metrics = cached.get('metrics', {})

    sample_cache = {s: load_train_samples(s) for s in SCENES}
    gt_cache = {}
    tgt_cache = {}

    for sig, d in sorted(state_dirs.items(), key=lambda kv: states[kv[0]]['state_id']):
        st = states[sig]
        if sig in cached_metrics and sig in cached_checks and cached_checks[sig].get('passed'):
            continue
        chk = verify_shot(d, st['scene'], st['material'], x_edits=False, noise_full=noise_full)
        assert chk['passed'], f'State capture failed verification: {st["state_id"]} ({sig}) {chk}'
        km = (st['key'], st['material'])
        if km not in gt_cache:
            gt_cache[km] = load_e40_gt_full(*km)
            tgt_cache[km] = load_e40_train_target(*km)
        full_5 = read_frame_5(d, 'full')
        met = compute_state_metrics(full_5, gt_cache[km], tgt_cache[km], sample_cache[st['scene']])
        met['state_id'] = st['state_id']
        met['job'] = chk['job']
        met['full_sha'] = chk['full_sha']
        met['shot_passed'] = chk['passed']
        met['repeat_max_rel'] = chk['repeat_max_rel']
        cached_checks[sig] = chk
        cached_metrics[sig] = met

    save(cache_path, dict(utc=now(), count=len(cached_metrics), checks=cached_checks, metrics=cached_metrics))
    return cached_metrics, cached_checks


def build_trajectory_table(manifest: dict, state_metrics: dict, state_checks: dict) -> list[dict]:
    """Assemble full trajectory.csv across all 72 trajectories (1,482 rows)."""
    events = rows(D / 'events.csv')
    # Group events by trajectory id to compute self-worsening vs own S0 and checkpoint flags
    by_id: dict[str, list[dict]] = {}
    for ev in events:
        by_id.setdefault(ev['id'], []).append(ev)

    traj_rows = []
    f_mismatches = []

    for ident in sorted(by_id):
        tr = manifest['trajectories'][ident]
        evs = sorted(by_id[ident], key=lambda x: int(x['k']))
        s0_met = state_metrics[evs[0]['state']]
        s0_worst = float(s0_met['worst_raw'])

        # Find last accepted event at <= 60s, 120s, 300s (among S0/step/L only, NOT R)
        acc_evs = [e for e in evs if e['role'] != 'R']
        last_acc_at = {}
        for cap in (60, 120, 300):
            elig = [e for e in acc_evs if float(e['billed_s']) <= cap]
            last_acc_at[cap] = int(elig[-1]['k']) if elig else None

        official_state_at = {
            cap: (tr['checks'][str(cap)]['state'] if tr['checks'][str(cap)] is not None else None)
            for cap in (60, 120, 300)
        }

        first_self_worsen_k = None
        for e in acc_evs:
            w = float(state_metrics[e['state']]['worst_raw'])
            if e['role'] != 'S0' and is_severe(s0_worst, w):
                first_self_worsen_k = int(e['k'])
                break

        for e in evs:
            sig = e['state']
            k_idx = int(e['k'])
            met = state_metrics[sig]
            chk = state_checks[sig]
            f_log = float(e['F'])
            f_rec = float(met['F_sampled_display'])
            f_diff = abs(f_rec - f_log)
            f_ok = f_diff <= max(1e-6, 1e-4 * f_log)
            if not f_ok:
                f_mismatches.append((ident, k_idx, e['role'], f_log, f_rec, f_diff))

            worst = float(met['worst_raw'])
            self_worse = is_severe(s0_worst, worst)

            row = dict(
                id=ident,
                phase=e['phase'],
                key=e['key'],
                scene=e['scene'],
                material=e['material'],
                method=e['method'],
                k=k_idx,
                role=e['role'],
                cameras=int(e['cameras']),
                cameras_net=int(e['cameras_net']),
                total_cameras=int(e['total_cameras']),
                elapsed_s=float(e['elapsed_s']),
                billed_s=float(e['billed_s']),
                source=e['source'],
                state_id=e['state_id'],
                state=sig,
                shot_passed=chk['passed'],
                repeat_max_rel=chk['repeat_max_rel'],
                F_log=f_log,
                F_sampled_display=f_rec,
                F_abs_diff=f_diff,
                F_match=f_ok,
                V0_samp_disp_mse=met['V0_samp_disp_mse'],
                T1_samp_disp_mse=met['T1_samp_disp_mse'],
                T2_samp_disp_mse=met['T2_samp_disp_mse'],
                V0_full_disp_mse=met['V0_full_disp_mse'],
                T1_full_disp_mse=met['T1_full_disp_mse'],
                T2_full_disp_mse=met['T2_full_disp_mse'],
                train_full_disp_mse=met['train_full_disp_mse'],
                V0_ss=met['V0_ss'], V0_gt=met['V0_gt'], V0_raw=met['V0_raw'],
                T1_ss=met['T1_ss'], T1_gt=met['T1_gt'], T1_raw=met['T1_raw'],
                T2_ss=met['T2_ss'], T2_gt=met['T2_gt'], T2_raw=met['T2_raw'],
                V3_ss=met['V3_ss'], V3_gt=met['V3_gt'], V3_raw=met['V3_raw'],
                V4_ss=met['V4_ss'], V4_gt=met['V4_gt'], V4_raw=met['V4_raw'],
                worst_raw=worst,
                worst_view=met['worst_view'],
                V3_top1_frac=met['V3_top1_frac'],
                V3_top10_frac=met['V3_top10_frac'],
                V3_top115_frac=met['V3_top115_frac'],
                V3_peak_gt=met['V3_peak_gt'],
                V3_peak_est=met['V3_peak_est'],
                V3_peak_err_pixel=met['V3_peak_err_pixel'],
                V3_peak_err_row_top=met['V3_peak_err_row_top'],
                V3_peak_err_col=met['V3_peak_err_col'],
                V4_top1_frac=met['V4_top1_frac'],
                V4_top10_frac=met['V4_top10_frac'],
                V4_top115_frac=met['V4_top115_frac'],
                V4_peak_gt=met['V4_peak_gt'],
                V4_peak_est=met['V4_peak_est'],
                V4_peak_err_pixel=met['V4_peak_err_pixel'],
                V4_peak_err_row_top=met['V4_peak_err_row_top'],
                V4_peak_err_col=met['V4_peak_err_col'],
                self_worse_vs_S0=self_worse,
                is_first_self_worsen=(e['role'] != 'R' and k_idx == first_self_worsen_k),
                is_last_accepted_60s=(e['role'] != 'R' and k_idx == last_acc_at[60]),
                is_last_accepted_120s=(e['role'] != 'R' and k_idx == last_acc_at[120]),
                is_last_accepted_300s=(e['role'] != 'R' and k_idx == last_acc_at[300]),
                matches_official_60s=(sig == official_state_at[60]),
                matches_official_120s=(sig == official_state_at[120]),
                matches_official_300s=(sig == official_state_at[300]),
            )
            traj_rows.append(row)

    print(f'Built trajectory table: {len(traj_rows)} rows, F mismatches: {len(f_mismatches)}', flush=True)
    if f_mismatches:
        print('  Sample F mismatches:', f_mismatches[:5], flush=True)
        raise RuntimeError(f'Training F reconciliation failed on {len(f_mismatches)} events!')
    return traj_rows


def align_pair_on_axis(
    comp: dict,
    ref_acc: list[dict],
    test_acc: list[dict],
    axis: str,
    tie_tol: float,
) -> tuple[list[dict], dict]:
    """Align two accepted-step trajectories (S0..L, excluding R) on `axis` ('cameras_net' or 'billed_s')."""
    val_fn = (lambda r: int(r['cameras_net'])) if axis == 'cameras_net' else (lambda r: float(r['billed_s']))
    ref_vals = [val_fn(r) for r in ref_acc]
    test_vals = [val_fn(r) for r in test_acc]
    assert ref_vals == sorted(ref_vals) and test_vals == sorted(test_vals)

    grid = sorted(set(ref_vals) | set(test_vals))
    both_ready = max(ref_vals[0], test_vals[0])
    common_end = min(ref_vals[-1], test_vals[-1])

    aligned = []
    ri = -1
    ti = -1
    prev_B = None
    prev_W = None
    prev_test_view = None

    for idx, t in enumerate(grid):
        ref_upd = False
        test_upd = False
        while ri + 1 < len(ref_acc) and ref_vals[ri + 1] <= t:
            ri += 1
            if ref_vals[ri] == t:
                ref_upd = True
        while ti + 1 < len(test_acc) and test_vals[ti + 1] <= t:
            ti += 1
            if test_vals[ti] == t:
                test_upd = True

        comparable = (ri >= 0 and ti >= 0 and t >= both_ready)
        r_row = ref_acc[ri] if ri >= 0 else None
        t_row = test_acc[ti] if ti >= 0 else None

        if not comparable:
            regime = 'waiting_for_S0'
        elif t == both_ready:
            regime = 'both_start'
        elif t <= common_end:
            regime = 'common_budget'
        elif t > ref_vals[-1]:
            regime = 'test_only_after_ref_stop'
        else:
            regime = 'ref_only_after_test_stop'

        B = float(r_row['worst_raw']) if comparable else None
        W_val = float(t_row['worst_raw']) if comparable else None
        sev = is_severe(B, W_val) if comparable else None

        if comparable and prev_B is not None:
            dB = B - prev_B
            dW = W_val - prev_W
            dWB = dW - dB
        else:
            dB = dW = dWB = None

        t_view = int(t_row['worst_view']) if comparable else None
        view_sw = (prev_test_view is not None and t_view != prev_test_view) if comparable else False

        aligned.append(dict(
            group=comp['group'],
            key=comp['key'],
            scene=comp['scene'],
            material=comp['material'],
            ref_id=comp['ref_id'],
            test_id=comp['test_id'],
            axis=axis,
            event_index=idx,
            axis_value=t,
            comparable=comparable,
            active_regime=regime,
            ref_updated=ref_upd,
            test_updated=test_upd,
            ref_k=int(r_row['k']) if r_row else '',
            test_k=int(t_row['k']) if t_row else '',
            ref_role=r_row['role'] if r_row else '',
            test_role=t_row['role'] if t_row else '',
            ref_cameras_net=int(r_row['cameras_net']) if r_row else '',
            test_cameras_net=int(t_row['cameras_net']) if t_row else '',
            ref_billed_s=float(r_row['billed_s']) if r_row else '',
            test_billed_s=float(t_row['billed_s']) if t_row else '',
            ref_state=r_row['state'] if r_row else '',
            test_state=t_row['state'] if t_row else '',
            ref_V3=float(r_row['V3_raw']) if comparable else '',
            ref_V4=float(r_row['V4_raw']) if comparable else '',
            B=B if comparable else '',
            test_V3=float(t_row['V3_raw']) if comparable else '',
            test_V4=float(t_row['V4_raw']) if comparable else '',
            W=W_val if comparable else '',
            ref_worst_view=int(r_row['worst_view']) if comparable else '',
            test_worst_view=t_view if comparable else '',
            test_worst_view_switched=view_sw,
            W_minus_B=(W_val - B) if comparable else '',
            W_over_B=(W_val / B) if (comparable and B > 0) else '',
            dB=dB if dB is not None else '',
            dW=dW if dW is not None else '',
            d_W_minus_B=dWB if dWB is not None else '',
            severe=sev if comparable else '',
        ))

        if comparable:
            prev_B = B
            prev_W = W_val
            prev_test_view = t_view

    # Extract pre-defined events along comparable events
    comp_evs = [a for a in aligned if a['comparable']]
    assert comp_evs, f'No comparable events for {comp}'

    # Initial order at first comparable event
    b0, w0 = float(comp_evs[0]['B']), float(comp_evs[0]['W'])
    if abs(w0 - b0) <= tie_tol:
        init_order = 'tie'
    elif w0 < b0:
        init_order = 'test_better'
    else:
        init_order = 'test_worse'

    # 1. Rank flip: first transition from W <= B + tol to W > B + tol
    rank_flip = None
    for j in range(1, len(comp_evs)):
        pb, pw = float(comp_evs[j - 1]['B']), float(comp_evs[j - 1]['W'])
        cb, cw = float(comp_evs[j]['B']), float(comp_evs[j]['W'])
        if pw <= pb + tie_tol and cw > cb + tie_tol:
            dw = cw - pw
            db = cb - pb
            if dw > tie_tol and db < -tie_tol:
                cause = 'both_test_worse_and_ref_better'
            elif dw > tie_tol and db > tie_tol:
                cause = 'both_worse_test_more'
            elif dw < -tie_tol and db < -tie_tol:
                cause = 'both_better_ref_more'
            elif dw > tie_tol:
                cause = 'test_worse_only'
            elif db < -tie_tol:
                cause = 'ref_better_only'
            else:
                cause = 'tie_break'
            rank_flip = dict(ev=comp_evs[j], cause=cause, dW=dw, dB=db)
            break

    # 2. First severe degradation
    first_sev = next((a for a in comp_evs if a['severe'] is True), None)

    # 3. Sustained severe degradation: first entry into >= 2 consecutive distinct comparable events that are severe
    sust_idx = None
    for j in range(len(comp_evs) - 1):
        if comp_evs[j]['severe'] is True and comp_evs[j + 1]['severe'] is True:
            sust_idx = j
            break
    sust_ev = comp_evs[sust_idx] if sust_idx is not None else None
    sust_before = comp_evs[sust_idx - 1] if (sust_idx is not None and sust_idx > 0) else None
    sust_after = comp_evs[sust_idx + 1] if sust_idx is not None else None
    recovered_after_sust = False
    if sust_idx is not None:
        recovered_after_sust = any(comp_evs[u]['severe'] is False for u in range(sust_idx + 2, len(comp_evs)))

    # Contiguous severe run extending to L (last event in comp_evs)
    final_seg_start = None
    if comp_evs[-1]['severe'] is True:
        u = len(comp_evs) - 1
        while u > 0 and comp_evs[u - 1]['severe'] is True:
            u -= 1
        final_seg_start = comp_evs[u]

    # Common budget diagnostics
    common_evs = [a for a in comp_evs if a['active_regime'] in ('both_start', 'common_budget')]
    common_sev_any = any(a['severe'] is True for a in common_evs)
    common_sev_final = bool(common_evs[-1]['severe']) if common_evs else False

    # Dominant driver across the trajectory (from start to L, and at onset)
    s0_test_view = int(comp_evs[0]['test_worst_view'])
    summary = dict(
        axis=axis,
        both_ready_value=both_ready,
        common_end_value=common_end,
        comparable_events=len(comp_evs),
        initial_order=init_order,
        rank_flip=rank_flip,
        first_severe=first_sev,
        sustained_severe=sust_ev,
        sustained_before=sust_before,
        sustained_after=sust_after,
        recovered_after_sustained=recovered_after_sust,
        final_severe_segment_start=final_seg_start,
        common_budget_severe_any=common_sev_any,
        common_budget_final_severe=common_sev_final,
        s0_test_worst_view=s0_test_view,
        L_severe=bool(comp_evs[-1]['severe']),
    )
    return aligned, summary


def build_crossings(manifest: dict, traj_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Build crossings.csv (48 comparisons) and aligned-events.csv (full union curves on both axes)."""
    tie_tol = float(read(W / 'noise.json')['tie'])
    by_id_acc: dict[str, list[dict]] = {}
    by_id_R: dict[str, dict] = {}
    for r in traj_rows:
        if r['role'] == 'R':
            by_id_R[r['id']] = r
        else:
            by_id_acc.setdefault(r['id'], []).append(r)

    for ident in by_id_acc:
        by_id_acc[ident].sort(key=lambda x: int(x['k']))

    # Single-arm self-worsen lookup
    self_worsen = {}
    for ident, acc in by_id_acc.items():
        first_sw = next((r for r in acc if r['is_first_self_worsen']), None)
        self_worsen[ident] = first_sw

    all_aligned = []
    crossings = []
    lvr_by_gk = {(r['group'], r['key']): r for r in rows(D / 'last-vs-return.csv')}

    for comp in all_comparisons():
        g, k = comp['group'], comp['key']
        r_id, t_id = comp['ref_id'], comp['test_id']
        ref_acc, test_acc = by_id_acc[r_id], by_id_acc[t_id]
        ref_R, test_R = by_id_R[r_id], by_id_R[t_id]
        lvr = lvr_by_gk[g, k]

        al_cam, sum_cam = align_pair_on_axis(comp, ref_acc, test_acc, 'cameras_net', tie_tol)
        al_sec, sum_sec = align_pair_on_axis(comp, ref_acc, test_acc, 'billed_s', tie_tol)
        all_aligned.extend(al_cam)
        all_aligned.extend(al_sec)

        sw_r = self_worsen[r_id]
        sw_t = self_worsen[t_id]

        def ev_pair_key(ev):
            return (ev['ref_k'], ev['test_k']) if ev is not None else None

        fs_c, fs_s = sum_cam['first_severe'], sum_sec['first_severe']
        ss_c, ss_s = sum_cam['sustained_severe'], sum_sec['sustained_severe']
        rf_c, rf_s = sum_cam['rank_flip'], sum_sec['rank_flip']

        first_sev_axes_agree = (ev_pair_key(fs_c) == ev_pair_key(fs_s))
        sust_sev_axes_agree = (ev_pair_key(ss_c) == ev_pair_key(ss_s))

        # Check 60s, 120s, 300s official sealed checkpoints vs last-accepted
        r_tr, t_tr = manifest['trajectories'][r_id], manifest['trajectories'][t_id]
        ck_info = {}
        for cap in ('60', '120', '300'):
            cap_i = int(cap)
            # Last accepted at <= cap
            r_la = [x for x in ref_acc if float(x['billed_s']) <= cap_i]
            t_la = [x for x in test_acc if float(x['billed_s']) <= cap_i]
            if r_la and t_la:
                ck_info[f'acc_{cap}s_B'] = float(r_la[-1]['worst_raw'])
                ck_info[f'acc_{cap}s_W'] = float(t_la[-1]['worst_raw'])
                ck_info[f'acc_{cap}s_severe'] = is_severe(ck_info[f'acc_{cap}s_B'], ck_info[f'acc_{cap}s_W'])
            else:
                ck_info[f'acc_{cap}s_B'] = 'NA'
                ck_info[f'acc_{cap}s_W'] = 'NA'
                ck_info[f'acc_{cap}s_severe'] = 'NA'
            rc, tc = r_tr['checks'][cap], t_tr['checks'][cap]
            ck_info[f'sealed_{cap}s_ref_stage'] = rc['stage'] if rc else 'NA'
            ck_info[f'sealed_{cap}s_test_stage'] = tc['stage'] if tc else 'NA'
            ck_info[f'sealed_{cap}s_ref_is_acc'] = bool(rc and r_la and rc['state'] == r_la[-1]['state']) if rc else 'NA'
            ck_info[f'sealed_{cap}s_test_is_acc'] = bool(tc and t_la and tc['state'] == t_la[-1]['state']) if tc else 'NA'

        R_sev = is_severe(float(ref_R['worst_raw']), float(test_R['worst_raw']))
        LL_sev = sum_cam['L_severe']
        assert str(R_sev) == lvr['RR_severe'] and str(LL_sev) == lvr['LL_severe']

        # Determine dominant driver at sustained onset (or first severe if no sustained)
        key_ev = ss_c or fs_c
        if key_ev is not None and key_ev['dW'] != '':
            dw_k, db_k = float(key_ev['dW']), float(key_ev['dB'])
            if dw_k > tie_tol and db_k < -tie_tol:
                onset_driver = 'both_test_worse_ref_better'
            elif dw_k > tie_tol and abs(dw_k) >= abs(db_k):
                onset_driver = 'test_worsened'
            elif db_k < -tie_tol and abs(db_k) > abs(dw_k):
                onset_driver = 'ref_improved'
            elif dw_k > db_k:
                onset_driver = 'test_worsened_more'
            else:
                onset_driver = 'ref_improved_more'
        else:
            onset_driver = 'NA'

        # Overall trajectory change S0 -> L
        dB_total = float(ref_acc[-1]['worst_raw']) - float(ref_acc[0]['worst_raw'])
        dW_total = float(test_acc[-1]['worst_raw']) - float(test_acc[0]['worst_raw'])

        crossings.append(dict(
            group=g, key=k, scene=comp['scene'], material=comp['material'],
            ref_id=r_id, test_id=t_id,
            in_core8=comp['in_core8'], in_core9=comp['in_core9'],
            strict_endpoint_reconciled=(lvr['reconciled'] == 'True'),
            stratum_reconciled=(lvr['stratum_reconciled'] == 'True'),
            ref_S0_raw=float(ref_acc[0]['worst_raw']),
            test_S0_raw=float(test_acc[0]['worst_raw']),
            ref_L_raw=float(ref_acc[-1]['worst_raw']),
            test_L_raw=float(test_acc[-1]['worst_raw']),
            ref_R_raw=float(ref_R['worst_raw']),
            test_R_raw=float(test_R['worst_raw']),
            dB_S0_to_L=dB_total,
            dW_S0_to_L=dW_total,
            ref_L_cameras_net=int(ref_acc[-1]['cameras_net']),
            test_L_cameras_net=int(test_acc[-1]['cameras_net']),
            common_budget_end_cameras=sum_cam['common_end_value'],
            common_budget_severe_any=sum_cam['common_budget_severe_any'],
            common_budget_final_severe=sum_cam['common_budget_final_severe'],
            initial_order_cam=sum_cam['initial_order'],
            # Self-worsening
            self_worsen_ref_cam=int(sw_r['cameras_net']) if sw_r else 'NA',
            self_worsen_ref_s=float(sw_r['billed_s']) if sw_r else 'NA',
            self_worsen_test_cam=int(sw_t['cameras_net']) if sw_t else 'NA',
            self_worsen_test_s=float(sw_t['billed_s']) if sw_t else 'NA',
            # Rank flip (cameras & seconds)
            rank_flip_cam=rf_c['ev']['axis_value'] if rf_c else 'NA',
            rank_flip_cause_cam=rf_c['cause'] if rf_c else 'NA',
            rank_flip_dW_cam=rf_c['dW'] if rf_c else 'NA',
            rank_flip_dB_cam=rf_c['dB'] if rf_c else 'NA',
            rank_flip_s=rf_s['ev']['axis_value'] if rf_s else 'NA',
            rank_flip_cause_s=rf_s['cause'] if rf_s else 'NA',
            # First severe (cameras & seconds)
            first_severe_cam=fs_c['axis_value'] if fs_c else 'NA',
            first_severe_ref_k_cam=fs_c['ref_k'] if fs_c else 'NA',
            first_severe_test_k_cam=fs_c['test_k'] if fs_c else 'NA',
            first_severe_regime_cam=fs_c['active_regime'] if fs_c else 'NA',
            first_severe_B_cam=fs_c['B'] if fs_c else 'NA',
            first_severe_W_cam=fs_c['W'] if fs_c else 'NA',
            first_severe_ref_V3_cam=fs_c['ref_V3'] if fs_c else 'NA',
            first_severe_ref_V4_cam=fs_c['ref_V4'] if fs_c else 'NA',
            first_severe_test_V3_cam=fs_c['test_V3'] if fs_c else 'NA',
            first_severe_test_V4_cam=fs_c['test_V4'] if fs_c else 'NA',
            first_severe_test_view_cam=fs_c['test_worst_view'] if fs_c else 'NA',
            first_severe_view_switched_vs_prev=(fs_c['test_worst_view_switched'] if fs_c else 'NA'),
            first_severe_view_switched_vs_S0=(int(fs_c['test_worst_view']) != sum_cam['s0_test_worst_view']) if fs_c else 'NA',
            first_severe_s=fs_s['axis_value'] if fs_s else 'NA',
            first_severe_ref_k_s=fs_s['ref_k'] if fs_s else 'NA',
            first_severe_test_k_s=fs_s['test_k'] if fs_s else 'NA',
            first_severe_axes_agree=first_sev_axes_agree,
            # Sustained severe (cameras & seconds)
            sustained_severe_cam=ss_c['axis_value'] if ss_c else 'NA',
            sustained_severe_ref_k_cam=ss_c['ref_k'] if ss_c else 'NA',
            sustained_severe_test_k_cam=ss_c['test_k'] if ss_c else 'NA',
            sustained_severe_regime_cam=ss_c['active_regime'] if ss_c else 'NA',
            sustained_severe_B_cam=ss_c['B'] if ss_c else 'NA',
            sustained_severe_W_cam=ss_c['W'] if ss_c else 'NA',
            sustained_severe_s=ss_s['axis_value'] if ss_s else 'NA',
            sustained_severe_axes_agree=sust_sev_axes_agree,
            recovered_after_sustained_cam=sum_cam['recovered_after_sustained'] if ss_c else 'NA',
            final_severe_seg_start_cam=sum_cam['final_severe_segment_start']['axis_value'] if sum_cam['final_severe_segment_start'] else 'NA',
            final_severe_seg_start_s=sum_sec['final_severe_segment_start']['axis_value'] if sum_sec['final_severe_segment_start'] else 'NA',
            onset_driver_cam=onset_driver,
            # Endpoint & return summary
            LL_severe=LL_sev,
            RR_severe=R_sev,
            R_only_trigger=(R_sev and not LL_sev),
            R_only_never_severe_in_traj=(R_sev and fs_c is None),
            endpoint_category=lvr['category'],
            **ck_info,
        ))

    return crossings, all_aligned


def run_p1(mode: str = 'all') -> dict:
    manifest = read(W / 'manifest.json')
    if mode == 'core8':
        stages = ('p0', 'p1_core8')
    elif mode == 'core9':
        stages = ('p0', 'p1_core8', 'p1_core9_extra')
    else:
        stages = ('p0', 'p1_core8', 'p1_core9_extra', 'p1_rest')

    state_metrics, state_checks = capture_and_score_all_states(stages)
    if mode != 'all':
        print(f'P1 partial mode {mode} complete ({len(state_metrics)} states scored)', flush=True)
        return dict(mode=mode, states_scored=len(state_metrics))

    assert len(state_metrics) == 1439, len(state_metrics)
    traj_rows = build_trajectory_table(manifest, state_metrics, state_checks)
    out('trajectory.csv', traj_rows)

    crossings, all_aligned = build_crossings(manifest, traj_rows)
    out('crossings.csv', crossings)
    out('aligned-events.csv', all_aligned)

    print('\n=== P1 CORE 9 CROSSING SUMMARY ===', flush=True)
    for c in crossings:
        if c['in_core9']:
            print(f"{c['group']:5s} {c['key']:18s} | flip={str(c['rank_flip_cam']):>5s} ({c['rank_flip_cause_cam']}) | "
                  f"1st_sev={str(c['first_severe_cam']):>5s} ({c['first_severe_regime_cam']}) | "
                  f"sust={str(c['sustained_severe_cam']):>5s} rec={c['recovered_after_sustained_cam']} | "
                  f"LL={c['LL_severe']} RR={c['RR_severe']} | driver={c['onset_driver_cam']} | "
                  f"axes_agree=({c['first_severe_axes_agree']},{c['sustained_severe_axes_agree']})", flush=True)

    summary = dict(
        utc=now(),
        states_scored=len(state_metrics),
        trajectory_rows=len(traj_rows),
        comparisons=len(crossings),
        aligned_rows=len(all_aligned),
    )
    save(W / 'p1-summary.json', summary)
    return summary


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    run_p1(mode)
