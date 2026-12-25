"""Build and freeze the E41-O replay manifest, deduplicated states, controls, and L-model estimates."""
from __future__ import annotations

import json
import zipfile
from collections import Counter

import numpy as np

from e41_base import (
    CORE8_COMPARISONS,
    CORE9_COMPARISONS,
    D,
    E40_COMMIT,
    E40_D,
    E40_W,
    KEYS,
    SCENES,
    T,
    H,
    W,
    all_comparisons,
    csv_rows_bytes,
    digest,
    f32_to_rig,
    is_severe,
    now,
    out,
    pair_arms,
    read,
    rig_to_f32,
    rows,
    save,
    sha,
    state_key,
    str_to_f32,
    verify_e40_sealed,
)


def compute_c3_l_models(ends_f64: dict[str, np.ndarray]) -> dict[str, dict]:
    """Reproduce E41 spec §2.3 linear-scaling L estimation for all C3 arms (V3, V4, worst)."""
    grams = {}
    transfers = {}
    for prefix in ('', 'p1/'):
        for r in rows(E40_D / (prefix + 'transfer.csv')):
            if r['id'] in ends_f64 and r['fit'] == r['material']:
                transfers[r['id']] = r
        for r in rows(E40_D / (prefix + 'response-gram.csv')):
            ident = r['id']
            if ident in transfers and transfers[ident]['fit'] == r['material']:
                grams[ident, int(r['view'])] = [np.array(json.loads(r[k]), dtype=np.float64)
                                                for k in ('gg', 'pp', 'gp')]
    est = {}
    for ident, xy in sorted(ends_f64.items()):
        if not ident.endswith('-C3'):
            continue
        x, y = xy[0], xy[1]  # L, R
        pos_diff = float(np.abs(x[:, :3] - y[:, :3]).max())
        assert pos_diff < 1e-5, (ident, pos_diff)
        w = x[:, 3] / y[:, 3]
        per_v = {}
        for v in (3, 4):
            gg, pp, gp = grams[ident, v]
            den = float(transfers[ident][f'V{v}_gt'])
            ss = float(4.0 * (gg.sum() + w @ pp @ w - 2.0 * gp.sum(axis=0) @ w))
            per_v[v] = float(np.sqrt(max(0.0, ss) / den))
        est[ident] = dict(
            id=ident,
            pos_diff_max=pos_diff,
            est_L_V3=per_v[3],
            est_L_V4=per_v[4],
            est_L_worst=max(per_v[3], per_v[4]),
            R_V3=float(transfers[ident]['V3']),
            R_V4=float(transfers[ident]['V4']),
            R_worst=float(transfers[ident]['worst']),
        )
    return est


def build_controls() -> list[dict]:
    """Programmatically build and verify the frozen P2 matched control table from E40 contrasts.csv."""
    contrasts = rows(E40_D / 'contrasts.csv')
    raw_c = [r for r in contrasts if r['metric'] == 'raw' and r['group'] in ('H-C', 'H-A', 'P1-C3', 'P1-H1')]
    s0_c = {(r['group'], r['key']): float(r['ref_value'])
            for r in contrasts if r['metric'] == 'S0_raw' and r['group'] in ('H-C', 'H-A', 'P1-C3', 'P1-H1')}
    severe_pairs = [r for r in raw_c if r['severe'] == 'True']
    assert len(severe_pairs) == 9, len(severe_pairs)

    expected = [
        ('H-C', 'inside-occluded', 'inside-overlap'),
        ('H-C', 'museum-overlap', 'museum-spread'),
        ('H-C', 'alchemist-overlap', 'alchemist-spread'),
        ('H-A', 'inside-spread', 'inside-weak'),
        ('P1-C3', 'museum-occluded', 'museum-spread'),
        ('P1-C3', 'alchemist-spread', 'alchemist-overlap'),
        ('P1-C3', 'alchemist-occluded', 'alchemist-weak'),
        ('P1-H1', 'inside-occluded', 'inside-weak'),
        ('P1-H1', 'museum-spread', 'museum-occluded'),
    ]

    # Track reuse of underlying trajectories or control pairs
    ctrl_key_counts = Counter()
    chosen_list = []
    for sp in severe_pairs:
        g, k, sc = sp['group'], sp['key'], sp['scene']
        cands = [r for r in raw_c if r['group'] == g and r['scene'] == sc and r['severe'] != 'True']
        ctrl = min(cands, key=lambda r: (abs(s0_c[g, r['key']] - s0_c[g, k]), r['key']))
        ck = ctrl['key']
        ctrl_key_counts[(sc, ck)] += 1
        chosen_list.append((g, k, ck, sp, ctrl))

    assert [(x[0], x[1], x[2]) for x in chosen_list] == expected, [(x[0], x[1], x[2]) for x in chosen_list]

    # Check reuse of trajectories across the 18 comparisons (9 severe + 9 controls)
    traj_usage = Counter()
    for g, k, ck, _, _ in chosen_list:
        for pair_key in (k, ck):
            r_id, t_id, _ = pair_arms(g, pair_key)
            traj_usage[r_id] += 1
            traj_usage[t_id] += 1

    controls = []
    for idx, (g, k, ck, sp, ctrl) in enumerate(chosen_list, 1):
        s_ref, s_test, mat = pair_arms(g, k)
        c_ref, c_test, _ = pair_arms(g, ck)
        s0_sev = s0_c[g, k]
        s0_ctl = s0_c[g, ck]
        reused = any(traj_usage[t] > 1 for t in (c_ref, c_test))
        note = 'large_S0_gap_noted' if g == 'H-A' else ('control_trajectory_reused' if reused else '')
        controls.append(dict(
            pair_index=idx,
            group=g,
            scene=k.split('-')[0],
            material=mat,
            severe_key=k,
            control_key=ck,
            severe_ref_id=s_ref,
            severe_test_id=s_test,
            control_ref_id=c_ref,
            control_test_id=c_test,
            severe_S0_ref_raw=s0_sev,
            control_S0_ref_raw=s0_ctl,
            S0_raw_gap=abs(s0_sev - s0_ctl),
            severe_R_ref_raw=float(sp['ref_value']),
            severe_R_test_raw=float(sp['test_value']),
            control_R_ref_raw=float(ctrl['ref_value']),
            control_R_test_raw=float(ctrl['test_value']),
            reused_control_trajectory=reused,
            matching_note=note,
        ))
    return controls


def build_manifest() -> dict:
    e40_digests = verify_e40_sealed()
    ret = {r['id']: r for r in rows(E40_D / 'returned.csv')}

    # Map which trajectories belong to core8 and core9
    core8_ids = set()
    for g, k in CORE8_COMPARISONS:
        r_id, t_id, _ = pair_arms(g, k)
        core8_ids.update([r_id, t_id])
    core9_ids = set(core8_ids)
    for g, k in CORE9_COMPARISONS:
        r_id, t_id, _ = pair_arms(g, k)
        core9_ids.update([r_id, t_id])
    assert len(core8_ids) == 16 and len(core9_ids) == 18

    raw_events = []
    trajectories = {}
    ends_f64 = {}
    earlier_probe_returns = []

    with zipfile.ZipFile(E40_D / 'solver.zip') as z:
        for ph in ('p0', 'p1'):
            blob = z.read(ph + '/sealed.json')
            assert sha(blob) == read(E40_D / f'seal-{ph}.json')['sha256']
            for a in json.loads(blob)['results']:
                if a['method'] == 'AL7':
                    continue
                ident = a['id']
                d = f'{ph}/solve/{ident}/'
                scores = {int(r['cameras']): r for r in csv_rows_bytes(z.read(d + 'scores.csv'))}
                acc = []
                for r in csv_rows_bytes(z.read(d + 'trust-trials.csv')):
                    if r['accepted'] != '1':
                        continue
                    c = 12 + 3 * int(r['query'])
                    assert scores[c]['stage'] == 'lm_trial'
                    assert abs(float(scores[c]['F']) - float(r['F']) + float(r['actual'])) < 1e-8
                    acc.append(c)
                assert len(acc) == a['cost']['accepted'] and acc == sorted(set(acc))
                best = int(ret[ident]['selected_cameras'])
                assert acc[-1] == int(ret[ident]['last_cameras'])
                assert best == min(scores, key=lambda c: float(scores[c]['F']))

                pre = a['prefix']
                pre_s = float(pre['seconds'])
                pre_cam = int(pre['train_cameras'])

                seq = []
                traj_events = []
                for k_idx, c in enumerate([12] + acc + [best]):
                    r = scores[c]
                    mat = str_to_f32(r['rig_xyzI'])
                    seq.append(mat)
                    role = 'S0' if k_idx == 0 else 'R' if k_idx > len(acc) else 'L' if k_idx == len(acc) else 'step'
                    sig = state_key(a['key'], a['material'], mat)
                    el_s = float(r['elapsed_s'])
                    # For S0, sealed.json timestamps S0 at prefix.seconds; retake finishes at prefix.seconds + elapsed_s
                    billed_s = pre_s if role == 'S0' else pre_s + el_s
                    ev = dict(
                        id=ident,
                        k=k_idx,
                        role=role,
                        cameras=c,
                        source=r['stage'],
                        F=r['F'],
                        state=sig,
                        rig_xyzI=r['rig_xyzI'],
                        phase=ph,
                        key=a['key'],
                        scene=a['scene'],
                        material=a['material'],
                        method=a['method'],
                        cameras_net=c - 12,
                        total_cameras=pre_cam + c,
                        elapsed_s=el_s,
                        billed_s=billed_s,
                        retake_billed_s=pre_s + el_s,
                        in_p0=role in ('S0', 'L', 'R'),
                        in_core8=ident in core8_ids,
                        in_core9=ident in core9_ids,
                    )
                    raw_events.append(ev)
                    traj_events.append(ev)

                assert np.array_equal(seq[0], rig_to_f32(a['S0']['rig']))
                assert np.array_equal(seq[-1], rig_to_f32(a['rig']))
                ends_f64[ident] = np.array(seq[-2:], dtype=np.float64)

                # Official sealed checkpoints (60, 120, 300s)
                ck = {}
                for sec_k in ('60', '120', '300'):
                    v = a['checks'][sec_k]
                    if v is not None:
                        v_mat = rig_to_f32(v['rig'])
                        ck[sec_k] = dict(
                            stage=v['stage'],
                            seconds=float(v['seconds']),
                            images=int(v['images']),
                            cameras=int(v['images']) - pre_cam,
                            cameras_net=int(v['images']) - pre_cam - 12,
                            F=float(v['F']),
                            state=state_key(a['key'], a['material'], v_mat),
                        )
                    else:
                        ck[sec_k] = None

                if best < acc[-1]:
                    earlier_probe_returns.append(dict(
                        id=ident, phase=ph, key=a['key'], material=a['material'], method=a['method'],
                        last_cameras=acc[-1], selected_cameras=best, source=scores[best]['stage'],
                        max_position_change_m=float(ret[ident]['max_position_change_m']),
                        max_intensity_change=float(ret[ident]['max_intensity_change']),
                    ))

                trajectories[ident] = dict(
                    id=ident,
                    phase=ph,
                    key=a['key'],
                    scene=a['scene'],
                    material=a['material'],
                    method=a['method'],
                    prefix_seconds=pre_s,
                    prefix_cameras=pre_cam,
                    accepted_count=len(acc),
                    last_cameras=acc[-1],
                    last_cameras_net=acc[-1] - 12,
                    selected_cameras=best,
                    selected_cameras_net=best - 12,
                    selected_source=scores[best]['stage'],
                    L_equals_R=bool(best == acc[-1]),
                    earlier_probe_return=bool(best < acc[-1]),
                    stop=a['stop'],
                    total_seconds=float(a['cost']['seconds']),
                    total_images=int(a['cost']['images']),
                    checks=ck,
                    S0_state=traj_events[0]['state'],
                    L_state=traj_events[-2]['state'],
                    R_state=traj_events[-1]['state'],
                )

    # Exact E41-O count verification
    assert len(trajectories) == 72, len(trajectories)
    p0_steps = sum(t['accepted_count'] for t in trajectories.values() if t['phase'] == 'p0')
    p1_steps = sum(t['accepted_count'] for t in trajectories.values() if t['phase'] == 'p1')
    assert (p0_steps, p1_steps) == (814, 524), (p0_steps, p1_steps)
    assert len(raw_events) == 1482, len(raw_events)
    assert len(earlier_probe_returns) == 3, earlier_probe_returns

    # Deduplicate states by (GT key, material, ordered rig float32 bytes) -> 1,439 states
    unique_sigs = sorted({ev['state'] for ev in raw_events})
    assert len(unique_sigs) == 1439, len(unique_sigs)
    sig_to_id = {sig: f's{idx:04d}' for idx, sig in enumerate(unique_sigs)}

    states = {}
    for ev in raw_events:
        sig = ev['state']
        sid = sig_to_id[sig]
        ev['state_id'] = sid
        if sig not in states:
            mat = str_to_f32(ev['rig_xyzI'])
            states[sig] = dict(
                state_id=sid,
                state=sig,
                key=ev['key'],
                scene=ev['scene'],
                material=ev['material'],
                rig_xyzI=ev['rig_xyzI'],
                rig=f32_to_rig(mat),
                roles=set(),
                trajectories=set(),
                in_p0=False,
                in_core8=False,
                in_core9=False,
            )
        st = states[sig]
        st['roles'].add(ev['role'])
        st['trajectories'].add(ev['id'])
        st['in_p0'] = st['in_p0'] or ev['in_p0']
        st['in_core8'] = st['in_core8'] or ev['in_core8']
        st['in_core9'] = st['in_core9'] or ev['in_core9']

    # Convert sets to sorted lists for JSON serialization
    state_list = []
    for sig in unique_sigs:
        st = states[sig]
        st['roles'] = sorted(st['roles'])
        st['trajectories'] = sorted(st['trajectories'])
        state_list.append(st)

    n_p0 = sum(st['in_p0'] for st in state_list)
    n_core8 = sum(st['in_core8'] for st in state_list)
    n_core9 = sum(st['in_core9'] for st in state_list)
    core8_acc = sum(trajectories[i]['accepted_count'] for i in core8_ids)
    assert n_p0 == 173, n_p0
    assert (core8_acc, n_core8) == (331, 358), (core8_acc, n_core8)
    assert n_core9 == 376, n_core9

    # Assign stage bucket for non-overlapping incremental execution (no duplicate captures)
    for st in state_list:
        if st['in_p0']:
            st['stage'] = 'p0'
        elif st['in_core8']:
            st['stage'] = 'p1_core8'
        elif st['in_core9']:
            st['stage'] = 'p1_core9_extra'
        else:
            st['stage'] = 'p1_rest'

    # Also compute §2.3 C3 L-model estimates
    l_models = compute_c3_l_models(ends_f64)

    # Verify controls table
    controls = build_controls()

    # Write events.csv (first 8 columns match Appendix build_e41.py verbatim)
    event_fields = [
        'id', 'k', 'role', 'cameras', 'source', 'F', 'state', 'rig_xyzI',
        'state_id', 'phase', 'key', 'scene', 'material', 'method',
        'cameras_net', 'total_cameras', 'elapsed_s', 'billed_s', 'retake_billed_s',
        'in_p0', 'in_core8', 'in_core9',
    ]
    out('events.csv', raw_events, fields=event_fields)
    out('controls.csv', controls)

    manifest = dict(
        utc=now(),
        commit=E40_COMMIT,
        e40_digests=e40_digests,
        counts=dict(
            trajectories=len(trajectories),
            p0_accepted_steps=p0_steps,
            p1_accepted_steps=p1_steps,
            events=len(raw_events),
            unique_states=len(state_list),
            p0_endpoint_states=n_p0,
            core8_accepted_steps=core8_acc,
            core8_unique_states=n_core8,
            core9_unique_states=n_core9,
            earlier_probe_returns=len(earlier_probe_returns),
            stage_counts=dict(Counter(st['stage'] for st in state_list)),
            by_scene_material={f'{s}-{m}': sum(st['scene'] == s and st['material'] == m for st in state_list)
                               for s in SCENES for m in ('A', 'C')},
        ),
        earlier_probe_returns=earlier_probe_returns,
        trajectories=trajectories,
        comparisons=all_comparisons(),
        controls=controls,
        c3_l_models=l_models,
        events_sha256=digest(D / 'events.csv'),
        controls_sha256=digest(D / 'controls.csv'),
    )
    save(W / 'manifest.json', manifest)
    save(W / 'states.json', {st['state']: st for st in state_list})
    print(f"Manifest built: {manifest['counts']}", flush=True)
    return manifest


if __name__ == '__main__':
    build_manifest()
