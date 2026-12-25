"""E41-O native Unity rendering harness.

Uses the exact E39/E40 Unity runtime (2022.3.62f3c1, URP 14.0.12, Forward+, D3D11,
448x256, 7 white Point lights, 9m range, Hard shadows, warmup + slot calibration).
When x_edits=True (noise check and P2), renders full first, then allhalf + dim1..7,
and repeat LAST ("首尾重复全亮"). When x_edits=False (P0/P1), renders full then repeat.
Alchemist C ALWAYS runs one task per cold Unity process.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import e39_host as host
import e40_solve as e40
from blackbox_e38_o_x_host import ADAPTER, EXP, P, staged

from e41_base import (
    E40_D,
    E40_W,
    FRAME_TOL,
    LOW_SIGNAL_MULT,
    N,
    VIEWS,
    W,
    charge,
    digest,
    encode,
    now,
    read,
    read_frame_5,
    save,
    sha,
)


def overlay() -> dict[str, bytes]:
    """E40 overlay with repeat placed AFTER dim1..7 so full and repeat bracket edits."""
    src = e40.overlay()
    code = src[EXP].decode('utf-8')
    old_full = 'Render(rig,"full"); Render(rig,"repeat");'
    assert code.count(old_full) == 1
    code = code.replace(old_full, 'Render(rig,"full");')
    anchor = '''                if(task.x_edits) for(int i=0;i<rig.Length;i++) {
                    var edited=(Lamp[])rig.Clone();
                    edited[i].intensity*=.5f;
                    Render(edited,"dim"+(i+1));
                }'''
    assert code.count(anchor) == 1
    code = code.replace(anchor, anchor + '\n                Render(rig,"repeat");')
    src[EXP] = code.encode('utf-8')
    return src


def expected_cameras(scene: str) -> list[dict]:
    """Frozen 5-view camera_ids dicts from E40 protocol.json."""
    cfg = read(E40_D / 'protocol.json')['inherited']['views']
    return [cfg[f'{scene}-{v}']['receipt']['camera_ids'][0] for v in VIEWS]


def expected_camera_sha(scene: str) -> str:
    """Frozen 5-view camera signature matching E40 stability.csv (canonical sorted keys)."""
    return sha(json.dumps(expected_cameras(scene), sort_keys=True, separators=(',', ':')).encode('utf-8'))


def expected_receivers_sha(scene: str, material: str) -> str | None:
    if material in ('A', 'C'):
        return read(E40_D / 'protocol.json')['acquisition'][f'online/acquire-{material}/{scene}-0']['receivers.txt']
    return None


def make_task(scene: str, task_id: str, material: str, rig: list[dict], x_edits: bool = False) -> dict:
    assert all(c.isalnum() or c == '-' for c in task_id), f'Invalid Unity task id: {task_id}'
    return host.cfg(scene, task_id, material, VIEWS, rig=rig, x_edits=x_edits)


def check_pair_noise(a: np.ndarray, b: np.ndarray, noise_level: float) -> tuple[bool, float, float]:
    """Check stability between two multi-view buffers (shape V x N x 3) against noise_level."""
    limit = LOW_SIGNAL_MULT * max(noise_level, 1e-12)
    max_rel = 0.0
    max_abs = 0.0
    passed = True
    for x, y in zip(a, b, strict=True):
        diff = x.astype(np.float64) - y.astype(np.float64)
        err = float(np.linalg.norm(diff))
        mag = float(np.linalg.norm(y.astype(np.float64)))
        rel = err / max(mag, 1e-12)
        max_rel = max(max_rel, rel)
        max_abs = max(max_abs, err)
        thresh = FRAME_TOL * mag if mag > limit else limit
        if err > thresh:
            passed = False
    return passed, max_rel, max_abs


def verify_shot(
    d: Path,
    scene: str,
    material: str,
    x_edits: bool,
    noise_full: float = 1e-12,
) -> dict:
    """Verify completion, slot order, atlas consistency, camera/receiver signatures, and full vs repeat."""
    if not (d / 'complete').is_file() or (d / 'failure.txt').is_file():
        return dict(
            job=d.relative_to(W).as_posix(),
            passed=False,
            reason='missing_complete_or_failure_file',
        )
    lines = (d / 'atlas.txt').read_text(encoding='utf-8').splitlines()
    names = [ln.split(' ', 1)[0] for ln in lines]
    sigs = [ln.split(' ', 1)[1] for ln in lines]
    expected_names = (
        ['full', 'allhalf'] + [f'dim{j}' for j in range(1, 8)] + ['repeat']
        if x_edits else ['full', 'repeat']
    )
    if names != expected_names:
        return dict(job=d.relative_to(W).as_posix(), passed=False, reason=f'unexpected_frames:{names}')

    order_ok = len(set(sigs)) == 1 and all(v.split('|')[0] == '1;2;3;4;5;6;7' for v in sigs[0].split('/'))
    cam = read(d / 'scene.json')['camera_ids']
    cam_ids_ok = [v['id'] for v in cam] == VIEWS
    cam_sha = sha(json.dumps(cam, sort_keys=True, separators=(',', ':')).encode('utf-8'))
    cam_ok = cam_ids_ok and (cam == expected_cameras(scene)) and (cam_sha == expected_camera_sha(scene))
    rec_sha = digest(d / 'receivers.txt')
    exp_rec = expected_receivers_sha(scene, material)
    rec_ok = (rec_sha == exp_rec) if exp_rec is not None else bool((d / 'receivers.txt').stat().st_size > 0)

    full = read_frame_5(d, 'full')
    rep = read_frame_5(d, 'repeat')
    assert full.shape == (5, N, 3) and rep.shape == (5, N, 3)
    stab_ok, max_rel, max_abs = check_pair_noise(full, rep, noise_full)

    if x_edits:
        for j in range(1, 8):
            arr = read_frame_5(d, f'dim{j}')
            assert arr.shape == (5, N, 3)

    ok = order_ok and cam_ok and rec_ok and stab_ok
    reasons = []
    if not order_ok:
        reasons.append('atlas_or_slot_order')
    if not cam_ok:
        reasons.append('camera_signature')
    if not rec_ok:
        reasons.append('receiver_signature')
    if not stab_ok:
        reasons.append(f'repeat_stability:{max_rel:.3e}')

    return dict(
        job=d.relative_to(W).as_posix(),
        scene=scene,
        material=material,
        x_edits=x_edits,
        passed=ok,
        reason=';'.join(reasons),
        order_ok=order_ok,
        camera_ok=cam_ok,
        receiver_ok=rec_ok,
        repeat_ok=stab_ok,
        repeat_max_rel=max_rel,
        repeat_max_abs=max_abs,
        order_sha=sha(sigs[0].encode('utf-8')),
        camera_sha=cam_sha,
        receivers_sha=rec_sha,
        full_sha=digest(d / 'full.rgb'),
        repeat_sha=digest(d / 'repeat.rgb'),
        **charge(d),
    )


def run_capture_group(
    root: Path,
    group_tag: str,
    tasks: list[dict],
    cold_per_task: bool = False,
    chunk_size: int = 80,
) -> dict[str, Path]:
    """Execute Unity x-render tasks with staged overlay. Resumable via per-task complete markers.

    Returns mapping from task['id'] -> output directory containing full.rgb, repeat.rgb, etc.
    """
    root.mkdir(parents=True, exist_ok=True)
    out_dirs: dict[str, Path] = {}
    if not tasks:
        return out_dirs

    # Determine already-complete tasks first so we don't even stage/launch Unity if all done!
    pending = []
    if cold_per_task:
        for t in tasks:
            subtag = f'{group_tag}-{t["id"]}'
            d = root / subtag / t['id']
            out_dirs[t['id']] = d
            if not (d / 'complete').is_file():
                pending.append((subtag, [t]))
    else:
        for c_idx in range(0, len(tasks), chunk_size):
            chunk = tasks[c_idx:c_idx + chunk_size]
            subtag = f'{group_tag}-c{c_idx // chunk_size:02d}' if len(tasks) > chunk_size else group_tag
            need = False
            for t in chunk:
                d = root / subtag / t['id']
                out_dirs[t['id']] = d
                if not (d / 'complete').is_file():
                    need = True
            if need:
                pending.append((subtag, chunk))

    if not pending:
        return out_dirs

    src = overlay()
    with staged(P, src):
        for idx, (subtag, batch) in enumerate(pending, 1):
            t0 = time.perf_counter()
            host.jobs(root, subtag, 'x-render', batch)
            dt = time.perf_counter() - t0
            print(f'[{now()}] {subtag} ({idx}/{len(pending)}, {len(batch)} tasks) done in {dt:.1f}s', flush=True)

    return out_dirs


def render_states(
    root: Path,
    stage_name: str,
    state_items: list[dict],
    x_edits: bool = False,
    chunk_size: int = 80,
) -> dict[str, Path]:
    """Render deduplicated states grouped by (scene, material).

    Strictly enforces cold-start per task for (alchemist, C).
    Returns mapping state_sig -> shot directory.
    """
    state_dirs: dict[str, Path] = {}
    # Group deterministically by (scene, material)
    by_sm: dict[tuple[str, str], list[dict]] = {}
    for st in state_items:
        by_sm.setdefault((st['scene'], st['material']), []).append(st)

    for (scene, material), items in sorted(by_sm.items()):
        items = sorted(items, key=lambda x: x['state_id'])
        tasks = [make_task(scene, st['state_id'], material, st['rig'], x_edits=x_edits) for st in items]
        cold = (scene == 'alchemist' and material == 'C')
        gtag = f'{stage_name}-{scene}-{material}'
        dirs = run_capture_group(root, gtag, tasks, cold_per_task=cold, chunk_size=chunk_size)
        for st in items:
            state_dirs[st['state']] = dirs[st['state_id']]
    return state_dirs
