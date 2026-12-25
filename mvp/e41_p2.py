"""E41-O P2: Per-lamp 50% dimming, fixed-ROI causation, Embree backprojection coverage,
signal-loss pipeline decomposition, and fixed-rig A/D material replay.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from e38_autolight_proxy import unproject
from e39_metrics import best, code, mat as gram_mat, metric as gram_metric, score as gram_score
from e40_metrics import edit as e40_edit
from blackbox_e37_o_report import evaluate as geo_evaluate

from e41_base import (
    D,
    E39_W,
    E40_D,
    E40_W,
    H,
    HEIGHT,
    LOW_SIGNAL_MULT,
    N,
    SCENES,
    T,
    VIEWS,
    W,
    WIDTH,
    display_curve,
    encode,
    is_severe,
    load_e40_gt_rigs,
    load_train_samples,
    now,
    out,
    raw_l2,
    read,
    read_frame_5,
    rows,
    save,
    sha,
    str_to_f32,
)
from e41_native import make_task, render_states, run_capture_group, verify_shot


def compact(x) -> str:
    return json.dumps(np.asarray(x).tolist(), separators=(',', ':'))


# ---------------------------------------------------------------------------
# 1. P2 Timepoint Selection (frozen from P1 crossings & controls.csv)
# ---------------------------------------------------------------------------

def build_p2_plan() -> dict:
    """Select up to 5 timepoints per severe comparison and matched control."""
    manifest = read(W / 'manifest.json')
    states = read(W / 'states.json')
    controls = rows(D / 'controls.csv')
    crossings = {(r['group'], r['key']): r for r in rows(D / 'crossings.csv')}

    # Load cameras_net aligned events grouped by (group, key)
    aligned_cam: dict[tuple[str, str], list[dict]] = {}
    for r in rows(D / 'aligned-events.csv'):
        if r['axis'] == 'cameras_net' and r['comparable'] == 'True':
            aligned_cam.setdefault((r['group'], r['key']), []).append(r)
    for k in aligned_cam:
        aligned_cam[k].sort(key=lambda x: int(x['event_index']))

    # Load trajectory rows indexed by (id, role) for R states
    traj_R = {r['id']: r for r in rows(D / 'trajectory.csv') if r['role'] == 'R'}
    traj_L = {r['id']: r for r in rows(D / 'trajectory.csv') if r['role'] == 'L'}

    def pick_at_cameras(ev_list: list[dict], target_cam: int) -> dict:
        """Latest aligned comparable event with axis_value <= target_cam."""
        chosen = ev_list[0]
        for e in ev_list:
            if int(e['axis_value']) <= target_cam:
                chosen = e
            else:
                break
        return chosen

    tp_rows = []
    comp_plans = []
    needed_dim_states: dict[str, dict] = {}
    needed_gts: set[tuple[str, str]] = set()
    needed_mat_replay_states: dict[tuple[str, str, str], dict] = {}  # (key, mat, state_sig) -> item
    needed_mat_replay_gts: set[tuple[str, str]] = set()

    for ctrl in controls:
        g = ctrl['group']
        s_key = ctrl['severe_key']
        c_key = ctrl['control_key']
        mat = ctrl['material']
        sc = ctrl['scene']

        sev_cr = crossings[g, s_key]
        sev_evs = aligned_cam[g, s_key]
        ctl_evs = aligned_cam[g, c_key]

        # Choose severe interior timepoints:
        # sustained severe -> (before, onset, after); else first severe -> (before, onset, after); else R-only -> ()
        r_only_trigger = (sev_cr['LL_severe'] == 'False' and sev_cr['RR_severe'] == 'True')
        interior_specs: list[tuple[str, dict]] = []
        event_kind = 'R_only'
        if sev_cr['sustained_severe_cam'] != 'NA':
            event_kind = 'R_only_after_recovered_sustained' if r_only_trigger else 'sustained_severe'
            onset_cam = int(sev_cr['sustained_severe_cam'])
            idx = next(j for j, e in enumerate(sev_evs) if int(e['axis_value']) == onset_cam)
            if idx > 0:
                interior_specs.append(('before', sev_evs[idx - 1]))
            interior_specs.append(('onset', sev_evs[idx]))
            if idx + 1 < len(sev_evs):
                interior_specs.append(('after', sev_evs[idx + 1]))
        elif sev_cr['first_severe_cam'] != 'NA':
            event_kind = 'R_only_after_recovered_first' if r_only_trigger else 'first_severe'
            onset_cam = int(sev_cr['first_severe_cam'])
            idx = next(j for j, e in enumerate(sev_evs) if int(e['axis_value']) == onset_cam)
            if idx > 0:
                interior_specs.append(('before', sev_evs[idx - 1]))
            interior_specs.append(('onset', sev_evs[idx]))
            if idx + 1 < len(sev_evs):
                interior_specs.append(('after', sev_evs[idx + 1]))

        # Assemble up to 5 timepoints for BOTH severe and matched control
        for pair_role, key_cur, ev_list, r_id, t_id in [
            ('severe', s_key, sev_evs, ctrl['severe_ref_id'], ctrl['severe_test_id']),
            ('control', c_key, ctl_evs, ctrl['control_ref_id'], ctrl['control_test_id']),
        ]:
            needed_gts.add((key_cur, mat))
            tps = []
            for tp_name, sev_ev in interior_specs:
                t_cam = int(sev_ev['axis_value'])
                ev = sev_ev if pair_role == 'severe' else pick_at_cameras(ev_list, t_cam)
                tps.append(dict(
                    timepoint=tp_name,
                    target_cameras_net=t_cam,
                    aligned_cameras_net=int(ev['axis_value']),
                    ref_k=int(ev['ref_k']),
                    test_k=int(ev['test_k']),
                    ref_cameras_net=int(ev['ref_cameras_net']),
                    test_cameras_net=int(ev['test_cameras_net']),
                    ref_state=ev['ref_state'],
                    test_state=ev['test_state'],
                ))
            # Always include L and R (total <= 5 timepoints: before, onset, after, L, R)
            r_L, t_L = traj_L[r_id], traj_L[t_id]
            r_R, t_R = traj_R[r_id], traj_R[t_id]
            tps.append(dict(
                timepoint='L',
                target_cameras_net=max(int(r_L['cameras_net']), int(t_L['cameras_net'])),
                aligned_cameras_net=max(int(r_L['cameras_net']), int(t_L['cameras_net'])),
                ref_k=int(r_L['k']), test_k=int(t_L['k']),
                ref_cameras_net=int(r_L['cameras_net']), test_cameras_net=int(t_L['cameras_net']),
                ref_state=r_L['state'], test_state=t_L['state'],
            ))
            tps.append(dict(
                timepoint='R',
                target_cameras_net=max(int(r_R['cameras_net']), int(t_R['cameras_net'])),
                aligned_cameras_net=max(int(r_R['cameras_net']), int(t_R['cameras_net'])),
                ref_k=int(r_R['k']), test_k=int(t_R['k']),
                ref_cameras_net=int(r_R['cameras_net']), test_cameras_net=int(t_R['cameras_net']),
                ref_state=r_R['state'], test_state=t_R['state'],
            ))
            assert len(tps) <= 5

            comp_plans.append(dict(
                pair_index=int(ctrl['pair_index']),
                group=g,
                pair_role=pair_role,
                key=key_cur,
                matched_key=c_key if pair_role == 'severe' else s_key,
                scene=sc,
                material=mat,
                ref_id=r_id,
                test_id=t_id,
                event_kind=event_kind,
                timepoints=tps,
            ))

            for tp in tps:
                tp_rows.append(dict(
                    pair_index=int(ctrl['pair_index']),
                    group=g, pair_role=pair_role, key=key_cur, scene=sc, material=mat,
                    ref_id=r_id, test_id=t_id, event_kind=event_kind, **tp,
                ))
                for arm_state in (tp['ref_state'], tp['test_state']):
                    needed_dim_states[arm_state] = states[arm_state]
                    if g == 'H-C':
                        for replay_m in ('A', 'D'):
                            needed_mat_replay_gts.add((key_cur, replay_m))
                            needed_mat_replay_states[(key_cur, replay_m, arm_state)] = dict(
                                state_id=f'{states[arm_state]["state_id"]}-{replay_m}',
                                state=f'{arm_state}@{replay_m}',
                                orig_state=arm_state,
                                key=key_cur,
                                scene=sc,
                                material=replay_m,
                                rig=states[arm_state]['rig'],
                            )

    out('p2-timepoints.csv', tp_rows)
    plan = dict(
        utc=now(),
        comparisons=comp_plans,
        dim_state_count=len(needed_dim_states),
        dim_gt_count=len(needed_gts),
        material_replay_state_count=len(needed_mat_replay_states),
        material_replay_gt_count=len(needed_mat_replay_gts),
        dim_states=sorted(needed_dim_states.keys()),
        dim_gts=sorted(list(x) for x in needed_gts),
        material_replay_states=list(needed_mat_replay_states.values()),
        material_replay_gts=sorted(list(x) for x in needed_mat_replay_gts),
    )
    save(W / 'p2-plan.json', plan)
    print(f"P2 plan built: {len(comp_plans)} comparisons, {len(needed_dim_states)} unique dim states, "
          f"{len(needed_gts)} GTs, {len(needed_mat_replay_states)} A/D material-replay states", flush=True)
    return plan


# ---------------------------------------------------------------------------
# 2. P2 Native Captures (dim1..7 + repeat last, plus A/D material replay)
# ---------------------------------------------------------------------------

def run_p2_captures(plan: dict) -> tuple[dict[str, Path], dict[tuple[str, str], Path], dict[str, Path], dict[tuple[str, str], Path]]:
    """Run all P2 Unity captures (deduplicated, resumable, Alchemist C cold per task)."""
    states = read(W / 'states.json')
    gt_rigs = load_e40_gt_rigs()
    noise_full = float(read(W / 'noise.json')['levels']['full'])

    # 2a. Capture P2 GT dim1..7 + full/repeat (首尾重复全亮)
    gt_items = []
    for k, m in plan['dim_gts']:
        sc = k.split('-')[0]
        gt_items.append(dict(
            state_id=f'gt-{k}-{m}',
            state=f'GT/{k}/{m}',
            key=k, scene=sc, material=m,
            rig=gt_rigs[k]['rig'],
        ))
    gt_dim_dirs_raw = render_states(W / 'p2-gt', 'p2gt', gt_items, x_edits=True, chunk_size=40)
    gt_dim_dirs = {}
    for item in gt_items:
        d = gt_dim_dirs_raw[item['state']]
        chk = verify_shot(d, item['scene'], item['material'], x_edits=True, noise_full=noise_full)
        assert chk['passed'], f'P2 GT dim failed: {item["state"]} {chk}'
        gt_dim_dirs[(item['key'], item['material'])] = d

    # 2b. Capture all deduplicated P2 state dim1..7 + full/repeat (首尾重复全亮)
    dim_items = [states[sig] for sig in plan['dim_states']]
    dim_dirs = render_states(W / 'p2-dim', 'p2dim', dim_items, x_edits=True, chunk_size=40)
    for st in dim_items:
        d = dim_dirs[st['state']]
        chk = verify_shot(d, st['scene'], st['material'], x_edits=True, noise_full=noise_full)
        assert chk['passed'], f'P2 state dim failed: {st["state_id"]} {chk}'

    # 2c. Capture P2.5 fixed-rig material replay (A and D only — fast batched!)
    mr_gt_items = []
    for k, m in plan['material_replay_gts']:
        sc = k.split('-')[0]
        mr_gt_items.append(dict(
            state_id=f'mrgt-{k}-{m}',
            state=f'MRGT/{k}/{m}',
            key=k, scene=sc, material=m,
            rig=gt_rigs[k]['rig'],
        ))
    mr_gt_dirs_raw = render_states(W / 'p2-mat', 'p2mrgt', mr_gt_items, x_edits=False, chunk_size=60)
    mr_gt_dirs = {}
    for item in mr_gt_items:
        d = mr_gt_dirs_raw[item['state']]
        chk = verify_shot(d, item['scene'], item['material'], x_edits=False, noise_full=noise_full)
        assert chk['passed'], f'P2 material-replay GT failed: {item["state"]} {chk}'
        mr_gt_dirs[(item['key'], item['material'])] = d

    mr_state_items = plan['material_replay_states']
    mr_dirs = render_states(W / 'p2-mat', 'p2mr', mr_state_items, x_edits=False, chunk_size=60)
    for item in mr_state_items:
        d = mr_dirs[item['state']]
        chk = verify_shot(d, item['scene'], item['material'], x_edits=False, noise_full=noise_full)
        assert chk['passed'], f'P2 material-replay state failed: {item["state_id"]} {chk}'

    return dim_dirs, gt_dim_dirs, mr_dirs, mr_gt_dirs


# ---------------------------------------------------------------------------
# 3. Embree Geometry & Backprojection Engine (depth + receiver ID + 10k samples)
# ---------------------------------------------------------------------------

def load_scene_geometry(scene: str) -> dict[int, dict]:
    """Raycast all 5 views (0, 5, 6, 3, 4) of `scene` with Embree to get depth, 3D points,
    receiver mesh index, receiver C-selection flag, camera intrinsics/extrinsics, and 10k sample masks.
    """
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh

    e40_views = read(E40_D / 'protocol.json')['inherited']['views']
    geom: dict[int, dict] = {}
    for v in VIEWS:
        folder = E39_W / 'V/geometry' / f'{scene}-{v}'
        meta = read(folder / 'meta.json')
        tris = np.fromfile(folder / 'triangles.f32', '<f4').reshape(-1, 3, 3)
        mesh_rows = rows(folder / 'mesh.csv')
        first_tri = np.array([int(r['first_triangle']) for r in mesh_rows], dtype=np.int64)
        mesh_idx = np.array([int(r['index']) for r in mesh_rows], dtype=np.int64)
        mesh_sel = np.array([int(r['selected']) for r in mesh_rows], dtype=np.int64)
        mesh_paths = [r['path'] for r in mesh_rows]

        # Verify meta.json projection matches frozen E40 camera_ids
        rec_cam = e40_views[f'{scene}-{v}']['receipt']['camera_ids'][0]
        assert np.allclose(meta['projection'], rec_cam['projection'], atol=1e-6), (scene, v)

        es = EmbreeScene()
        TriangleMesh(es, tris)

        world = np.array(meta['world'], dtype=np.float64).reshape(4, 4).T
        world[:3, 2] *= -1.0  # positive Z forward (matching unproject)
        proj = np.array(meta['projection'], dtype=np.float64).reshape(4, 4).T
        k_mat = np.array([
            [proj[0, 0] * WIDTH / 2.0, 0.0, WIDTH / 2.0],
            [0.0, proj[1, 1] * HEIGHT / 2.0, HEIGHT / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        eye = world[:3, 3].copy()
        R = world[:3, :3].copy()  # columns are camera axes in world coords; orthonormal
        rays = unproject(np.ones((HEIGHT, WIDTH)), k_mat, world).reshape(-1, 3) - eye

        res = es.run(
            np.ascontiguousarray(np.broadcast_to(eye, rays.shape) + meta['near'] * rays, '<f4'),
            np.ascontiguousarray(rays, '<f4'),
            output=1,
        )
        depth = res['tfar'].astype(np.float64) + float(meta['near'])
        prim = res['primID'].astype(np.int64)
        valid = (prim >= 0) & (depth < float(meta['far']))
        depth[~valid] = 0.0
        pts = unproject(depth.reshape(HEIGHT, WIDTH), k_mat, world).reshape(-1, 3)

        rec_id = np.full(N, -1, dtype=np.int64)
        rec_sel = np.zeros(N, dtype=bool)
        if valid.any():
            pos = np.searchsorted(first_tri, prim[valid], side='right') - 1
            rec_id[valid] = mesh_idx[pos]
            rec_sel[valid] = (mesh_sel[pos] == 1)

        sample_mask = np.zeros(N, dtype=bool)
        sample_ids = None
        if v in T:
            with np.load(folder / 'surface.npz') as g:
                assert np.allclose(depth, g['depth'], atol=1e-7), (scene, v)
                sample_ids = g['ids'].astype(np.int64)
                sample_mask[sample_ids] = True

        # Self-reprojection sanity check on valid pixels
        if valid.any():
            test_idx = np.flatnonzero(valid)[::97]
            xc = (pts[test_idx] - eye) @ R
            uf = k_mat[0, 0] * (xc[:, 0] / xc[:, 2]) + k_mat[0, 2]
            vf = k_mat[1, 1] * (xc[:, 1] / xc[:, 2]) + k_mat[1, 2]
            u_exp = test_idx % WIDTH
            r_exp = test_idx // WIDTH
            assert np.max(np.abs(uf - (u_exp + 0.5))) < 1e-3, (scene, v)
            assert np.max(np.abs(vf - (r_exp + 0.5))) < 1e-3, (scene, v)
            assert np.max(np.abs(xc[:, 2] - depth[test_idx])) < 1e-4, (scene, v)

        geom[v] = dict(
            near=float(meta['near']),
            far=float(meta['far']),
            eye=eye,
            R=R,
            K=k_mat,
            pts=pts,
            depth=depth,
            valid=valid,
            receiver_id=rec_id,
            receiver_selected=rec_sel,
            mesh_paths=mesh_paths,
            sample_ids=sample_ids,
            sample_mask=sample_mask,
        )
    return geom


def project_roi_to_train(
    geom: dict[int, dict],
    held_view: int,
    roi_pix: np.ndarray,
    weights: np.ndarray,
) -> dict:
    """Backproject held-out ROI pixels into all 3 training views (V0, T1, T2) at 0.5x, 1.0x, 2.0x depth tol."""
    hg = geom[held_view]
    w_sum = float(weights.sum())
    w_norm = weights / w_sum if w_sum > 0 else np.ones_like(weights) / max(len(weights), 1)
    valid_h = hg['valid'][roi_pix]
    pts_h = hg['pts'][roi_pix]
    rec_h = hg['receiver_id'][roi_pix]
    sel_h = hg['receiver_selected'][roi_pix]

    per_view = {}
    union_vis = {m: np.zeros(len(roi_pix), dtype=bool) for m in (0.5, 1.0, 2.0)}
    union_hit = {m: np.zeros(len(roi_pix), dtype=bool) for m in (0.5, 1.0, 2.0)}
    union_frust = np.zeros(len(roi_pix), dtype=bool)

    for tv in T:
        tg = geom[tv]
        xc = (pts_h - tg['eye']) @ tg['R']
        z = xc[:, 2]
        safe_z = np.where(z > 1e-6, z, 1.0)
        uf = tg['K'][0, 0] * (xc[:, 0] / safe_z) + tg['K'][0, 2]
        vf = tg['K'][1, 1] * (xc[:, 1] / safe_z) + tg['K'][1, 2]
        u = np.floor(uf).astype(np.int64)
        r = np.floor(vf).astype(np.int64)
        in_f = valid_h & (z > tg['near']) & (z < tg['far']) & (u >= 0) & (u < WIDTH) & (r >= 0) & (r < HEIGHT)
        union_frust |= in_f

        proj_idx = np.where(in_f, r * WIDTH + u, 0)
        hit_valid = in_f & tg['valid'][proj_idx]
        same_rec = hit_valid & (tg['receiver_id'][proj_idx] == rec_h)
        dz = np.abs(z - tg['depth'][proj_idx])

        vis_by_m = {}
        hit_by_m = {}
        for mult in (0.5, 1.0, 2.0):
            tol = mult * np.maximum(0.01, 0.005 * np.maximum(z, 0.0))
            depth_ok = hit_valid & (dz <= tol)
            vis = same_rec & depth_ok
            samp = vis & tg['sample_mask'][proj_idx]
            vis_by_m[mult] = vis
            hit_by_m[mult] = samp
            union_vis[mult] |= vis
            union_hit[mult] |= samp

        # At 1.0x tolerance, break down failure reasons for pixels inside frustum
        tol1 = np.maximum(0.01, 0.005 * np.maximum(z, 0.0))
        depth_ok1 = hit_valid & (dz <= tol1)
        depth_occ1 = in_f & (~depth_ok1)
        rec_mis1 = in_f & depth_ok1 & (~same_rec)

        vis_proj_pixels = np.unique(proj_idx[vis_by_m[1.0]]) if vis_by_m[1.0].any() else np.array([], dtype=np.int64)
        hit_proj_pixels = np.unique(proj_idx[hit_by_m[1.0]]) if hit_by_m[1.0].any() else np.array([], dtype=np.int64)

        per_view[tv] = dict(
            in_frustum_w=float(w_norm[in_f].sum()),
            depth_occluded_w=float(w_norm[depth_occ1].sum()),
            receiver_mismatch_w=float(w_norm[rec_mis1].sum()),
            vis_05x_w=float(w_norm[vis_by_m[0.5]].sum()),
            vis_1x_w=float(w_norm[vis_by_m[1.0]].sum()),
            vis_2x_w=float(w_norm[vis_by_m[2.0]].sum()),
            vis_1x_pix_frac=float(vis_by_m[1.0].mean()) if len(roi_pix) else 0.0,
            sample_hit_05x_w=float(w_norm[hit_by_m[0.5]].sum()),
            sample_hit_1x_w=float(w_norm[hit_by_m[1.0]].sum()),
            sample_hit_2x_w=float(w_norm[hit_by_m[2.0]].sum()),
            sample_hit_count=int(len(hit_proj_pixels)),
            vis_proj_pixels=vis_proj_pixels,
            hit_proj_pixels=hit_proj_pixels,
            vis_mask=vis_by_m[1.0],
            proj_idx=proj_idx,
        )

    return dict(
        roi_valid_w=float(w_norm[valid_h].sum()),
        roi_c_selected_w=float(w_norm[sel_h].sum()),
        roi_receiver_ids=sorted({int(x) for x in rec_h[valid_h]}),
        per_view=per_view,
        union_in_frustum_w=float(w_norm[union_frust].sum()),
        union_vis_05x_w=float(w_norm[union_vis[0.5]].sum()),
        union_vis_1x_w=float(w_norm[union_vis[1.0]].sum()),
        union_vis_2x_w=float(w_norm[union_vis[2.0]].sum()),
        union_vis_1x_pix_frac=float(union_vis[1.0].mean()) if len(roi_pix) else 0.0,
        union_sample_hit_05x_w=float(w_norm[union_hit[0.5]].sum()),
        union_sample_hit_1x_w=float(w_norm[union_hit[1.0]].sum()),
        union_sample_hit_2x_w=float(w_norm[union_hit[2.0]].sum()),
        union_vis_mask=union_vis[1.0],
        union_hit_mask=union_hit[1.0],
    )


# ---------------------------------------------------------------------------
# 4. Full P2 Scoring: lamp-response.csv, coverage.csv, material-replay.csv
# ---------------------------------------------------------------------------

def load_dim_bundle(d: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (full[5,N,3], dims[7,5,N,3], resp[7,5,N,3]) in float64."""
    full = read_frame_5(d, 'full').astype(np.float64)
    dims = np.stack([read_frame_5(d, f'dim{j}').astype(np.float64) for j in range(1, 8)], axis=0)
    resp = full[None, ...] - dims  # p_j = full - dim_j
    return full, dims, resp


def fixed_perm_edit_scores(maps: dict[int, np.ndarray], perm: np.ndarray, noise: float) -> tuple[float | None, float | None]:
    """Compute E_geo and E_rest under a fixed permutation `perm` (shape (7,))."""
    m = maps[3] + maps[4]
    gg = np.diag(m[0])
    peak = int(np.argmax(gg))
    num = gram_metric(m)[np.arange(7), perm]
    rest = np.arange(7) != peak

    def ratio(x, y, n):
        return float(np.sqrt(x / y)) if y > (3.0 * noise) ** 2 * 2 * n else None

    return ratio(num.sum(), gg.sum(), 7), ratio(num[rest].sum(), gg[rest].sum(), 6)


def run_p2() -> dict:
    manifest = read(W / 'manifest.json')
    states = read(W / 'states.json')
    gt_rigs = load_e40_gt_rigs()
    noise_info = read(W / 'noise.json')
    noise_resp = float(noise_info['levels']['response'])
    noise_full = float(noise_info['levels']['full'])

    plan = build_p2_plan()
    dim_dirs, gt_dim_dirs, mr_dirs, mr_gt_dirs = run_p2_captures(plan)

    # Load Embree scene geometries once per scene
    geom_by_scene = {s: load_scene_geometry(s) for s in SCENES}
    sample_by_scene = {s: load_train_samples(s) for s in SCENES}

    # Cache GT bundles & training targets
    gt_bundle_cache = {}
    tgt_cache = {}
    for k, m in plan['dim_gts']:
        gt_bundle_cache[k, m] = load_dim_bundle(gt_dim_dirs[k, m])
        tgt_cache[k, m] = np.fromfile(E40_W / 'online/p0/targets' / f'{k}-{m}-3.rgb', '<f4').reshape(3, N, 3).astype(np.float64)

    # Precompute per-state Gram matrices & dynamic E_geo / E_rest (deduplicated)
    gram_rows = []
    state_edit_cache = {}  # state_sig -> dict(maps, geo_perm, E_geo_dyn, E_rest_dyn, d_max, physical, shares_by_view)
    for sig in plan['dim_states']:
        st = states[sig]
        k, m = st['key'], st['material']
        gt_full, _, gt_resp = gt_bundle_cache[k, m]
        est_full, _, est_resp = load_dim_bundle(dim_dirs[sig])

        maps = {}
        shares = {}
        norms = {}
        for vi, v in enumerate(VIEWS):
            g_flat = gt_resp[:, vi].reshape(7, -1)
            p_flat = est_resp[:, vi].reshape(7, -1)
            m3 = gram_mat(g_flat, p_flat)
            maps[v] = m3
            pp_diag = np.maximum(np.diag(m3[1]), 0.0)
            p_sum = float(pp_diag.sum())
            shares[v] = (pp_diag / p_sum) if p_sum > 0 else np.zeros(7)
            norms[v] = np.sqrt(pp_diag)
            gram_rows.append(dict(
                state_id=st['state_id'], state=sig, key=k, material=m, view=v,
                gg=compact(m3[0]), pp=compact(m3[1]), gp=compact(m3[2]),
            ))
        # Combined held-out V3+V4 share
        pp_held = np.maximum(np.diag(maps[3][1]) + np.diag(maps[4][1]), 0.0)
        shares['held'] = (pp_held / pp_held.sum()) if pp_held.sum() > 0 else np.zeros(7)

        row_ed, _, _ = e40_edit(maps, dict(state=sig), gt_rigs[k]['rig'], st['rig'], noise_resp)
        geo_perm = np.array([int(x) - 1 for x in row_ed['geo'].split(';')], dtype=np.int64)
        state_edit_cache[sig] = dict(
            maps=maps,
            geo_perm=geo_perm,
            geo_str=row_ed['geo'],
            E_geo_dyn=row_ed['E_geo'],
            E_rest_dyn=row_ed['E_rest'],
            E_strong_dyn=row_ed['E_strong'],
            strong_gt_lamp=row_ed['strong'],
            d_max=row_ed['d_max'],
            physical=row_ed['physical'],
            shares=shares,
            norms=norms,
        )

    out('p2-gram.csv', gram_rows)

    lamp_rows = []
    coverage_rows = []
    material_rows = []
    roi_store = {}  # saved for example figure generation!

    # Process all 18 comparisons (9 severe + 9 controls)
    for cp in plan['comparisons']:
        g = cp['group']
        prole = cp['pair_role']
        k = cp['key']
        sc = cp['scene']
        m = cp['material']
        r_id, t_id = cp['ref_id'], cp['test_id']
        tps = cp['timepoints']
        tp_map = {t['timepoint']: t for t in tps}

        gt_full, _, gt_resp = gt_bundle_cache[k, m]
        tgt_3 = tgt_cache[k, m]
        geom = geom_by_scene[sc]
        sids = sample_by_scene[sc]

        # Fixed R geometric permutation for each arm
        ref_R_perm = state_edit_cache[tp_map['R']['ref_state']]['geo_perm']
        test_R_perm = state_edit_cache[tp_map['R']['test_state']]['geo_perm']

        # Determine primary transition (prev_tp -> event_tp) for ROI & coverage:
        # If R_only trigger (LL was NOT severe, R triggered severe), focus on L -> R; else before -> onset.
        if cp['event_kind'].startswith('R_only'):
            prev_tp_name, event_tp_name = 'L', 'R'
        elif 'onset' in tp_map and 'before' in tp_map:
            prev_tp_name, event_tp_name = 'before', 'onset'
        elif 'onset' in tp_map:
            prev_tp_name, event_tp_name = 'onset', 'onset'
        else:
            prev_tp_name, event_tp_name = 'L', 'R'

        prev_tp = tp_map[prev_tp_name]
        event_tp = tp_map[event_tp_name]

        # Compute held-out Raw at prev_tp and event_tp on both arms to decide roi_mode
        def arm_raws(sig: str) -> tuple[float, float, float, int]:
            f = read_frame_5(dim_dirs[sig], 'full').astype(np.float64)
            v3 = raw_l2(f[3], gt_full[3])[2]
            v4 = raw_l2(f[4], gt_full[4])[2]
            return v3, v4, max(v3, v4), (4 if v4 > v3 else 3)

        r_prev_v3, r_prev_v4, B_prev, r_prev_wv = arm_raws(prev_tp['ref_state'])
        r_ev_v3, r_ev_v4, B_ev, r_ev_wv = arm_raws(event_tp['ref_state'])
        t_prev_v3, t_prev_v4, W_prev, t_prev_wv = arm_raws(prev_tp['test_state'])
        t_ev_v3, t_ev_v4, W_ev, t_ev_wv = arm_raws(event_tp['test_state'])

        dW = W_ev - W_prev
        dB = B_ev - B_prev
        # If main driver of widening W - B is reference improvement (dB < 0 and |dB| > max(0, dW))
        if dB < -1e-6 and abs(dB) > max(0.0, dW) and dW <= 0.005:
            roi_mode = 'ref_decrease'
            tracked_arm = 'ref'
            event_view = r_prev_wv
            prev_sig_tr = prev_tp['ref_state']
            ev_sig_tr = event_tp['ref_state']
        else:
            roi_mode = 'test_increase'
            tracked_arm = 'test'
            event_view = t_ev_wv
            prev_sig_tr = prev_tp['test_state']
            ev_sig_tr = event_tp['test_state']

        ev_vi = VIEWS.index(event_view)
        prev_full_tr, _, prev_resp_tr = load_dim_bundle(dim_dirs[prev_sig_tr])
        ev_full_tr, ev_dims_tr, ev_resp_tr = load_dim_bundle(dim_dirs[ev_sig_tr])

        sq_prev = np.sum((prev_full_tr[ev_vi] - gt_full[ev_vi]) ** 2, axis=1)
        sq_ev = np.sum((ev_full_tr[ev_vi] - gt_full[ev_vi]) ** 2, axis=1)
        delta_sq = (sq_prev - sq_ev) if roi_mode == 'ref_decrease' else (sq_ev - sq_prev)
        pos_idx = np.flatnonzero(delta_sq > 0.0)
        if len(pos_idx) > 0:
            order = pos_idx[np.argsort(-delta_sq[pos_idx])]
            roi_pix = order[:115]
            roi_weights = delta_sq[roi_pix]
            roi_source = 'positive_delta_top115'
        else:
            # Fallback (e.g. if control state did not change between prev_tp and event_tp): top 115 error pixels at event_tp
            roi_pix = np.argsort(-sq_ev)[:115]
            roi_weights = sq_ev[roi_pix]
            roi_source = 'fallback_top115_event_error'

        roi_store[f'{g}|{prole}|{k}'] = dict(
            group=g, pair_role=prole, key=k, scene=sc, material=m,
            prev_tp=prev_tp_name, event_tp=event_tp_name,
            roi_mode=roi_mode, tracked_arm=tracked_arm, event_view=event_view,
            roi_source=roi_source, roi_pix=roi_pix.tolist(),
            prev_sig=prev_sig_tr, event_sig=ev_sig_tr,
            ref_prev_sig=prev_tp['ref_state'], ref_event_sig=event_tp['ref_state'],
            test_prev_sig=prev_tp['test_state'], test_event_sig=event_tp['test_state'],
            L_ref_sig=tp_map['L']['ref_state'], L_test_sig=tp_map['L']['test_state'],
            R_ref_sig=tp_map['R']['ref_state'], R_test_sig=tp_map['R']['test_state'],
        )

        # ---- P2.1 & P2.2: Per-lamp rows across ALL timepoints and BOTH arms ----
        for arm_name, arm_id, fix_R_perm in [('ref', r_id, ref_R_perm), ('test', t_id, test_R_perm)]:
            prev_rig_arr = None
            for tp in tps:
                tp_name = tp['timepoint']
                sig = tp[f'{arm_name}_state']
                st = states[sig]
                rig_arr = str_to_f32(st['rig_xyzI']).astype(np.float64)
                ed = state_edit_cache[sig]
                e_geo_fixR, e_rest_fixR = fixed_perm_edit_scores(ed['maps'], fix_R_perm, noise_resp)
                perm_jumped = not np.array_equal(ed['geo_perm'], fix_R_perm)

                est_full, est_dims, est_resp = load_dim_bundle(dim_dirs[sig])

                # Compute dimming effect on ROI & full V3/V4 for each slot j=1..7
                roi_sse_full = float(np.sum((est_full[ev_vi, roi_pix] - gt_full[ev_vi, roi_pix]) ** 2))
                v3_sse_full = float(np.sum((est_full[3] - gt_full[3]) ** 2))
                v4_sse_full = float(np.sum((est_full[4] - gt_full[4]) ** 2))

                roi_deltas = []
                v3_deltas = []
                v4_deltas = []
                for j in range(7):
                    roi_sse_d = float(np.sum((est_dims[j, ev_vi, roi_pix] - gt_full[ev_vi, roi_pix]) ** 2))
                    v3_sse_d = float(np.sum((est_dims[j, 3] - gt_full[3]) ** 2))
                    v4_sse_d = float(np.sum((est_dims[j, 4] - gt_full[4]) ** 2))
                    roi_deltas.append(roi_sse_d - roi_sse_full)
                    v3_deltas.append(v3_sse_d - v3_sse_full)
                    v4_deltas.append(v4_sse_d - v4_sse_full)

                # Slot movement vs previous timepoint in this arm's P2 sequence
                if prev_rig_arr is not None:
                    pos_moves_cm = np.linalg.norm(rig_arr[:, :3] - prev_rig_arr[:, :3], axis=1) * 100.0
                    int_ratios = rig_arr[:, 3] / prev_rig_arr[:, 3]
                else:
                    pos_moves_cm = np.zeros(7)
                    int_ratios = np.ones(7)

                shares_ev = ed['shares'][event_view]
                max_energy_slot = int(np.argmax(shares_ev)) + 1
                max_drop_slot = int(np.argmin(roi_deltas)) + 1  # most negative delta = largest error drop when dimmed

                # Record max training view share for each slot
                for j in range(7):
                    tr_shares = [float(ed['shares'][tv][j]) for tv in T]
                    moved = bool(pos_moves_cm[j] > 1e-4 or abs(int_ratios[j] - 1.0) > 1e-6)
                    lamp_rows.append(dict(
                        pair_index=cp['pair_index'], group=g, pair_role=prole, key=k, scene=sc, material=m,
                        arm=arm_name, id=arm_id, timepoint=tp_name,
                        cameras_net=tp[f'{arm_name}_cameras_net'],
                        state_id=st['state_id'], state=sig,
                        event_view=event_view, roi_mode=roi_mode, is_tracked_arm=(arm_name == tracked_arm),
                        slot=j + 1,
                        V0_share=float(ed['shares'][0][j]),
                        T1_share=float(ed['shares'][5][j]),
                        T2_share=float(ed['shares'][6][j]),
                        V3_share=float(ed['shares'][3][j]),
                        V4_share=float(ed['shares'][4][j]),
                        event_view_share=float(shares_ev[j]),
                        held_share=float(ed['shares']['held'][j]),
                        train_max_share=max(tr_shares),
                        event_view_resp_norm=float(ed['norms'][event_view][j]),
                        roi_sse_full=roi_sse_full,
                        roi_sse_delta_dim=roi_deltas[j],
                        full_v3_sse_delta_dim=v3_deltas[j],
                        full_v4_sse_delta_dim=v4_deltas[j],
                        is_max_energy_slot=(j + 1 == max_energy_slot),
                        is_max_error_drop_slot=(j + 1 == max_drop_slot),
                        is_moved_slot=moved,
                        pos_move_cm=float(pos_moves_cm[j]),
                        intensity_ratio=float(int_ratios[j]),
                        E_geo_dyn=ed['E_geo_dyn'],
                        E_rest_dyn=ed['E_rest_dyn'],
                        E_geo_fixR=e_geo_fixR,
                        E_rest_fixR=e_rest_fixR,
                        geo_perm_dyn=ed['geo_str'],
                        geo_perm_R=code(fix_R_perm),
                        perm_jumped=perm_jumped,
                    ))
                prev_rig_arr = rig_arr

        # ---- P2.3 & P2.4: Coverage backprojection & 3-level signal-loss pipeline ----
        proj = project_roi_to_train(geom, event_view, roi_pix, roi_weights)

        # Identify offending slot at event_tp on tracked_arm (use max_error_drop_slot if it actually drops error, else max_energy_slot)
        ev_rows_tr = [r for r in lamp_rows
                      if r['pair_index'] == cp['pair_index'] and r['pair_role'] == prole
                      and r['arm'] == tracked_arm and r['timepoint'] == event_tp_name]
        best_drop_row = min(ev_rows_tr, key=lambda r: r['roi_sse_delta_dim'])
        max_energy_row = max(ev_rows_tr, key=lambda r: r['event_view_share'])
        moved_slots = [r['slot'] for r in ev_rows_tr if r['is_moved_slot']]
        focus_slot = best_drop_row['slot'] if best_drop_row['roi_sse_delta_dim'] < 0 else max_energy_row['slot']
        focus_j = focus_slot - 1

        # Held-out ROI mean squared response of focus_slot at event_tp
        held_roi_resp_msq = float(np.mean(np.sum(ev_resp_tr[focus_j, ev_vi, roi_pix] ** 2, axis=1)))
        held_roi_delta_sse = float(np.sum(sq_ev[roi_pix] - sq_prev[roi_pix]))  # signed (event - prev)
        held_full_delta_sse = float(np.sum(sq_ev - sq_prev))

        # Compute display errors for prev_tp and event_tp across all 3 training views
        disp_prev = display_curve(prev_full_tr[:3])
        disp_ev = display_curve(ev_full_tr[:3])
        disp_sq_prev = np.sum((disp_prev - tgt_3) ** 2, axis=2)  # shape (3, N)
        disp_sq_ev = np.sum((disp_ev - tgt_3) ** 2, axis=2)
        hdr_sq_prev = np.sum((prev_full_tr[:3] - gt_full[:3]) ** 2, axis=2)  # shape (3, N)
        hdr_sq_ev = np.sum((ev_full_tr[:3] - gt_full[:3]) ** 2, axis=2)

        F_prev = float(np.mean(np.concatenate([disp_sq_prev[i, sids[i]] for i in range(3)])) / 3.0)
        F_ev = float(np.mean(np.concatenate([disp_sq_ev[i, sids[i]] for i in range(3)])) / 3.0)
        total_F_delta = F_ev - F_prev

        # Collect per-training-view signal breakdown + union aggregates
        union_proj_hdr_prev = 0.0
        union_proj_hdr_ev = 0.0
        union_proj_disp_prev = 0.0
        union_proj_disp_ev = 0.0
        union_proj_samp_prev = 0.0
        union_proj_samp_ev = 0.0
        union_proj_peak_hdr = 0.0
        union_lamp_proj_msq_list = []

        per_tv_out = {}
        for ti, tv in enumerate(T):
            pv = proj['per_view'][tv]
            vis_px = pv['vis_proj_pixels']
            hit_px = pv['hit_proj_pixels']

            hdr_p = float(hdr_sq_prev[ti, vis_px].sum()) if len(vis_px) else 0.0
            hdr_e = float(hdr_sq_ev[ti, vis_px].sum()) if len(vis_px) else 0.0
            disp_p = float(disp_sq_prev[ti, vis_px].sum()) if len(vis_px) else 0.0
            disp_e = float(disp_sq_ev[ti, vis_px].sum()) if len(vis_px) else 0.0
            samp_p = float(disp_sq_prev[ti, hit_px].sum()) if len(hit_px) else 0.0
            samp_e = float(disp_sq_ev[ti, hit_px].sum()) if len(hit_px) else 0.0
            all_samp_p = float(disp_sq_prev[ti, sids[ti]].sum())
            all_samp_e = float(disp_sq_ev[ti, sids[ti]].sum())

            full_hdr_d = float(hdr_sq_ev[ti].sum() - hdr_sq_prev[ti].sum())
            full_disp_d = float((disp_sq_ev[ti].sum() - disp_sq_prev[ti].sum()) / (3.0 * N))
            samp_view_d = float((all_samp_e - all_samp_p) / 90000.0)
            proj_samp_d = float((samp_e - samp_p) / 90000.0)
            out_samp_d = samp_view_d - proj_samp_d

            if len(vis_px):
                lp_sq = np.sum(ev_resp_tr[focus_j, ti, vis_px] ** 2, axis=1)
                all_lp_sq = np.sum(ev_resp_tr[:, ti, vis_px] ** 2, axis=(0, 2))
                lp_msq = float(np.mean(lp_sq))
                lp_share_reg = float(lp_sq.sum() / all_lp_sq.sum()) if all_lp_sq.sum() > 0 else 0.0
                pk_hdr = float(max(ev_full_tr[ti, vis_px].max(), gt_full[ti, vis_px].max()))
                union_lamp_proj_msq_list.append(lp_msq)
                union_proj_peak_hdr = max(union_proj_peak_hdr, pk_hdr)
            else:
                lp_msq = 0.0
                lp_share_reg = 0.0
                pk_hdr = 0.0

            union_proj_hdr_prev += hdr_p
            union_proj_hdr_ev += hdr_e
            union_proj_disp_prev += disp_p
            union_proj_disp_ev += disp_e
            union_proj_samp_prev += samp_p
            union_proj_samp_ev += samp_e

            per_tv_out[tv] = dict(
                vis_px_count=int(len(vis_px)),
                hit_px_count=int(len(hit_px)),
                vis_w_05x=pv['vis_05x_w'],
                vis_w_1x=pv['vis_1x_w'],
                vis_w_2x=pv['vis_2x_w'],
                in_frustum_w=pv['in_frustum_w'],
                depth_occluded_w=pv['depth_occluded_w'],
                receiver_mismatch_w=pv['receiver_mismatch_w'],
                sample_hit_w_1x=pv['sample_hit_1x_w'],
                lamp_proj_msq=lp_msq,
                lamp_proj_share=lp_share_reg,
                proj_hdr_delta_sse=hdr_e - hdr_p,
                full_hdr_delta_sse=full_hdr_d,
                proj_disp_delta_sse=disp_e - disp_p,
                full_disp_delta_mse=full_disp_d,
                proj_samp_disp_delta_mse_contrib=proj_samp_d,
                outside_samp_disp_delta_mse_contrib=out_samp_d,
                view_samp_disp_delta_mse_contrib=samp_view_d,
            )

        # Noise threshold for signal detection (3 * noise_full squared times pixel count, min 1e-12)
        noise_sse_thr = max(1e-12, (LOW_SIGNAL_MULT * noise_full) ** 2 * 115 * 3)
        proj_hdr_delta = union_proj_hdr_ev - union_proj_hdr_prev
        proj_disp_delta = union_proj_disp_ev - union_proj_disp_prev
        proj_samp_delta_contrib = (union_proj_samp_ev - union_proj_samp_prev) / 90000.0
        outside_samp_delta_contrib = total_F_delta - proj_samp_delta_contrib

        max_lamp_proj_msq = max(union_lamp_proj_msq_list) if union_lamp_proj_msq_list else 0.0
        lamp_proj_vs_held_ratio = (max_lamp_proj_msq / held_roi_resp_msq) if held_roi_resp_msq > 1e-12 else 0.0

        # Check tolerance sensitivity (whether 0.5x or 2.0x crosses the 0.5 visibility boundary)
        vis_05, vis_1, vis_2 = proj['union_vis_05x_w'], proj['union_vis_1x_w'], proj['union_vis_2x_w']
        tol_changes_vis_flag = not ((vis_05 < 0.5) == (vis_1 < 0.5) == (vis_2 < 0.5))

        # Five coexisting evidence flags (sign-aware for test_increase vs ref_decrease)
        sign = 1.0 if roi_mode == 'test_increase' else -1.0
        aligned_hdr_sig = sign * proj_hdr_delta
        aligned_disp_sig = sign * proj_disp_delta
        aligned_samp_sig = sign * proj_samp_delta_contrib

        ev_uncovered = bool(vis_1 < 0.5)
        ev_visible_no_similar_response = bool(
            (not ev_uncovered) and (lamp_proj_vs_held_ratio < 0.1 or aligned_hdr_sig <= noise_sse_thr)
        )
        # Display compression: HDR signal present in projected region, yet display relative change is heavily compressed or HDR saturates
        hdr_rel = aligned_hdr_sig / max(union_proj_hdr_prev, 1e-12) if aligned_hdr_sig > noise_sse_thr else 0.0
        disp_rel = aligned_disp_sig / max(union_proj_disp_prev, 1e-12) if aligned_disp_sig > 0 else 0.0
        ev_display_compression = bool(
            (not ev_uncovered) and aligned_hdr_sig > noise_sse_thr and (
                (hdr_rel > 0 and disp_rel < 0.25 * hdr_rel) or union_proj_peak_hdr > 2.0
            )
        )
        ev_sampling_missed = bool(
            (not ev_uncovered) and aligned_disp_sig > noise_sse_thr and (
                proj['union_sample_hit_1x_w'] == 0.0 or aligned_samp_sig <= 1e-12
            )
        )
        # Offset by other regions: for visible test_increase regions, local sampled display MSE rises (>0) while total F drops (<0)
        ev_offset_by_other = bool(
            (not ev_uncovered) and roi_mode == 'test_increase' and proj_samp_delta_contrib > 1e-12 and total_F_delta < 0.0
        )

        # Save one union row + 3 per-view rows? Keeping 1 comprehensive row per comparison in coverage.csv
        # with union + V0 + T1 + T2 columns makes analysis crystal clear and 1 row per comparison!
        cov_row = dict(
            pair_index=cp['pair_index'], group=g, pair_role=prole, key=k, scene=sc, material=m,
            stratum_reconciled=(not (sc == 'alchemist' and m == 'C')),
            event_kind=cp['event_kind'], prev_tp=prev_tp_name, event_tp=event_tp_name,
            roi_mode=roi_mode, tracked_arm=tracked_arm, event_view=event_view,
            roi_source=roi_source, roi_pixel_count=int(len(roi_pix)),
            roi_c_selected_w=proj['roi_c_selected_w'],
            roi_receiver_ids=';'.join(map(str, proj['roi_receiver_ids'])),
            dW_event=dW, dB_event=dB,
            held_roi_delta_sse=held_roi_delta_sse,
            held_full_delta_sse=held_full_delta_sse,
            focus_slot=focus_slot,
            max_energy_slot=max_energy_row['slot'],
            max_error_drop_slot=best_drop_row['slot'],
            moved_slots=';'.join(map(str, moved_slots)),
            held_roi_lamp_msq=held_roi_resp_msq,
            # Union coverage across V0, T1, T2
            union_in_frustum_w=proj['union_in_frustum_w'],
            union_vis_05x_w=vis_05,
            union_vis_1x_w=vis_1,
            union_vis_2x_w=vis_2,
            union_vis_1x_pix_frac=proj['union_vis_1x_pix_frac'],
            tol_sensitivity_changes_flag=tol_changes_vis_flag,
            union_sample_hit_05x_w=proj['union_sample_hit_05x_w'],
            union_sample_hit_1x_w=proj['union_sample_hit_1x_w'],
            union_sample_hit_2x_w=proj['union_sample_hit_2x_w'],
            max_train_lamp_proj_msq=max_lamp_proj_msq,
            lamp_proj_vs_held_ratio=lamp_proj_vs_held_ratio,
            union_proj_peak_hdr=union_proj_peak_hdr,
            # 3-stage signal pipeline (union of projected visible pixels)
            union_proj_hdr_delta_sse=proj_hdr_delta,
            union_proj_disp_delta_sse=proj_disp_delta,
            union_proj_samp_delta_mse_contrib=proj_samp_delta_contrib,
            outside_samp_delta_mse_contrib=outside_samp_delta_contrib,
            total_F_prev=F_prev,
            total_F_event=F_ev,
            total_F_delta=total_F_delta,
            # 5 coexisting mechanism flags
            ev_uncovered=ev_uncovered,
            ev_visible_no_similar_response=ev_visible_no_similar_response,
            ev_display_compression=ev_display_compression,
            ev_sampling_missed=ev_sampling_missed,
            ev_offset_by_other_regions=ev_offset_by_other,
        )
        for tv, vname in ((0, 'V0'), (5, 'T1'), (6, 'T2')):
            d_tv = per_tv_out[tv]
            for fk, fv in d_tv.items():
                cov_row[f'{vname}_{fk}'] = fv
        coverage_rows.append(cov_row)

        # ---- P2.5: Material Replay (C, A, D) for H-C severe + H-C controls ----
        if g == 'H-C':
            tp_rec_by_name = {}
            for tp in tps:
                tp_name = tp['timepoint']
                r_sig = tp['ref_state']
                t_sig = tp['test_state']
                rec_by_m = {}
                for rep_m in ('C', 'A', 'D'):
                    if rep_m == 'C':
                        g_f = gt_full
                        r_f = read_frame_5(dim_dirs[r_sig], 'full').astype(np.float64)
                        t_f = read_frame_5(dim_dirs[t_sig], 'full').astype(np.float64)
                    else:
                        g_f = read_frame_5(mr_gt_dirs[k, rep_m], 'full').astype(np.float64)
                        r_f = read_frame_5(mr_dirs[f'{r_sig}@{rep_m}'], 'full').astype(np.float64)
                        t_f = read_frame_5(mr_dirs[f'{t_sig}@{rep_m}'], 'full').astype(np.float64)
                    r_v3, r_v4 = raw_l2(r_f[3], g_f[3])[2], raw_l2(r_f[4], g_f[4])[2]
                    t_v3, t_v4 = raw_l2(t_f[3], g_f[3])[2], raw_l2(t_f[4], g_f[4])[2]
                    r_w, t_w = max(r_v3, r_v4), max(t_v3, t_v4)
                    r_roi_sse = float(np.sum((r_f[ev_vi, roi_pix] - g_f[ev_vi, roi_pix]) ** 2))
                    t_roi_sse = float(np.sum((t_f[ev_vi, roi_pix] - g_f[ev_vi, roi_pix]) ** 2))
                    rec_by_m[rep_m] = dict(
                        ref_V3=r_v3, ref_V4=r_v4, ref_worst=r_w,
                        test_V3=t_v3, test_V4=t_v4, test_worst=t_w,
                        severe=is_severe(r_w, t_w),
                        ref_roi_sse=r_roi_sse, test_roi_sse=t_roi_sse,
                        test_peak_event_view=float(t_f[ev_vi].max()),
                        gt_peak_event_view=float(g_f[ev_vi].max()),
                    )
                tp_rec_by_name[tp_name] = (tp, rec_by_m)

            prev_rec_m = tp_rec_by_name[prev_tp_name][1]
            ev_rec_m = tp_rec_by_name[event_tp_name][1]
            onset_delta = {
                rm_k: (ev_rec_m[rm_k]['test_roi_sse'] - prev_rec_m[rm_k]['test_roi_sse'])
                if roi_mode == 'test_increase'
                else (prev_rec_m[rm_k]['ref_roi_sse'] - ev_rec_m[rm_k]['ref_roi_sse'])
                for rm_k in ('C', 'A', 'D')
            }
            onset_err_persists_A = bool(onset_delta['A'] > noise_sse_thr)
            onset_err_persists_D = bool(onset_delta['D'] > noise_sse_thr)

            for tp in tps:
                tp_name = tp['timepoint']
                _, rec_by_m = tp_rec_by_name[tp_name]
                r_sig = tp['ref_state']
                t_sig = tp['test_state']
                for rep_m in ('C', 'A', 'D'):
                    rm = rec_by_m[rep_m]
                    material_rows.append(dict(
                        pair_index=cp['pair_index'], group=g, pair_role=prole, key=k, scene=sc,
                        timepoint=tp_name, cameras_net=tp['aligned_cameras_net'],
                        ref_id=r_id, test_id=t_id, ref_state=r_sig, test_state=t_sig,
                        event_view=event_view, roi_pixel_count=int(len(roi_pix)),
                        replay_material=rep_m,
                        **rm,
                        onset_roi_delta_C=onset_delta['C'],
                        onset_roi_delta_A=onset_delta['A'],
                        onset_roi_delta_D=onset_delta['D'],
                        onset_error_persists_A=onset_err_persists_A,
                        onset_error_persists_D=onset_err_persists_D,
                        severe_in_C=rec_by_m['C']['severe'],
                        severe_in_A=rec_by_m['A']['severe'],
                        severe_in_D=rec_by_m['D']['severe'],
                        material_sensitive_C_only=bool(
                            rec_by_m['C']['severe'] and (not rec_by_m['A']['severe']) and (not rec_by_m['D']['severe'])
                        ),
                    ))

    out('lamp-response.csv', lamp_rows)
    out('coverage.csv', coverage_rows)
    out('material-replay.csv', material_rows)
    save(W / 'p2-rois.json', roi_store)

    print('\n=== P2 COVERAGE & SIGNAL-LOSS SUMMARY (9 SEVERE + 9 CONTROLS) ===', flush=True)
    for r in coverage_rows:
        flags = [k[3:] for k in ('ev_uncovered', 'ev_visible_no_similar_response',
                                 'ev_display_compression', 'ev_sampling_missed',
                                 'ev_offset_by_other_regions') if r[k]]
        print(f"{r['group']:5s} [{r['pair_role']:7s}] {r['key']:18s} | mode={r['roi_mode']:13s} V{r['event_view']} | "
              f"slot(E={r['max_energy_slot']},drop={r['max_error_drop_slot']},mov={r['moved_slots'] or '-'}) | "
              f"vis1x={r['union_vis_1x_w']:.3f} hit1x={r['union_sample_hit_1x_w']:.3f} | "
              f"flags={','.join(flags) or 'none'}", flush=True)

    summary = dict(
        utc=now(),
        lamp_rows=len(lamp_rows),
        coverage_rows=len(coverage_rows),
        material_rows=len(material_rows),
        gram_rows=len(gram_rows),
    )
    save(W / 'p2-summary.json', summary)
    return summary


if __name__ == '__main__':
    run_p2()
