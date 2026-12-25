"""E41-O cost accounting, protocol finalization, receipt archiving, and hash index."""
from __future__ import annotations

import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from e41_base import (
    D,
    E40_COMMIT,
    E40_D,
    FRAME_TOL,
    LOW_SIGNAL_MULT,
    ROOT,
    SCENES,
    SEVERE_DELTA,
    SEVERE_RATIO,
    VIEWS,
    W,
    digest,
    encode,
    now,
    out,
    put,
    read,
    rows,
    save,
    sha,
)
from e41_native import overlay


def classify_job(rel_path: str) -> str:
    prefixes = [
        ('noise/', 'noise_cold_starts'),
        ('states/p0-', 'p0_endpoints'),
        ('l-repeat/', 'p0_L_independent_repeat'),
        ('alchemist-c-diag/', 'p0_alchemist_c_diag'),
        ('p1c8-diag/', 'p1_coplanar_diag'),
        ('failed-batches/', 'p1_discarded_coplanar_batch'),
        ('states/p1c8-', 'p1_core8_remaining'),
        ('states/p1c9-', 'p1_core9_extra'),
        ('states/p1rest-', 'p1_full_remaining'),
        ('p2-gt/', 'p2_gt_dim'),
        ('p2-dim/', 'p2_state_dim'),
        ('p2-mat/p2mrgt-', 'p2_material_replay_gt'),
        ('p2-mat/p2mr-', 'p2_material_replay_states'),
    ]
    for pref, cat in prefixes:
        if rel_path.startswith(pref):
            return cat
    return 'other'


def account_costs() -> list[dict]:
    """Compute actual native render counts, seconds, and disk bytes across all E41-O stages."""
    job_rows = []
    by_cat = defaultdict(list)

    for p in sorted(W.rglob('charge.csv')):
        rel = p.parent.relative_to(W).as_posix()
        cat = classify_job(rel)
        c = rows(p)[0]
        disk_bytes = sum(f.stat().st_size for f in p.parent.iterdir() if f.is_file())
        rgb_files = len(list(p.parent.glob('*.rgb')))
        rec = dict(
            job=rel,
            category=cat,
            rgb_files=rgb_files,
            disk_bytes=disk_bytes,
            images=int(float(c['images'])),
            total_s=float(c['total_s']),
            render_s=float(c['render_s']),
            readback_s=float(c['readback_s']),
        )
        job_rows.append(rec)
        by_cat[cat].append(rec)

    out('native-cost.csv', job_rows)

    proc_rows = []
    wall_by_cat = defaultdict(float)
    procs_by_cat = defaultdict(int)
    for p in sorted(W.rglob('binary-*.json')):
        meta = read(p)
        rel = p.relative_to(W).as_posix()
        # Map process json path to category
        tag_rel = rel.replace('binary-', '')
        cat = classify_job(tag_rel)
        log = p.parent / meta['log']
        entries = re.findall(r'\[E32-C\] (\S+?) complete in ([.0-9]+)s',
                             log.read_text(encoding='utf-8', errors='replace'))
        active = sum(float(s) for _, s in entries)
        wall = float(meta['wall_seconds'])
        wall_by_cat[cat] += wall
        procs_by_cat[cat] += 1
        proc_rows.append(dict(
            process=rel,
            category=cat,
            wall_s=wall,
            logged_tasks=len(entries),
            logged_s=active,
            startup_overhead_s=wall - active,
            log=meta['log'],
            log_sha=digest(log),
            assemblies=encode(meta['assemblies']),
        ))
    out('process-cost.csv', proc_rows)

    summary_rows = []
    order_cats = [
        'noise_cold_starts',
        'p0_endpoints',
        'p0_L_independent_repeat',
        'p1_core8_remaining',
        'p1_core9_extra',
        'p1_full_remaining',
        'p2_gt_dim',
        'p2_state_dim',
        'p2_material_replay_gt',
        'p2_material_replay_states',
    ]
    for cat in order_cats + [c for c in sorted(by_cat) if c not in order_cats]:
        q = by_cat.get(cat, [])
        if not q:
            continue
        summary_rows.append(dict(
            category=cat,
            tasks=len(q),
            unity_processes=procs_by_cat[cat],
            total_images=sum(r['images'] for r in q),
            rgb_files=sum(r['rgb_files'] for r in q),
            disk_mb=round(sum(r['disk_bytes'] for r in q) / (1024 * 1024), 2),
            task_total_s=round(sum(r['total_s'] for r in q), 3),
            render_s=round(sum(r['render_s'] for r in q), 3),
            readback_s=round(sum(r['readback_s'] for r in q), 3),
            wall_s=round(wall_by_cat[cat], 3),
        ))
    # Total row
    summary_rows.append(dict(
        category='TOTAL',
        tasks=sum(r['tasks'] for r in summary_rows),
        unity_processes=sum(r['unity_processes'] for r in summary_rows),
        total_images=sum(r['total_images'] for r in summary_rows),
        rgb_files=sum(r['rgb_files'] for r in summary_rows),
        disk_mb=round(sum(r['disk_mb'] for r in summary_rows), 2),
        task_total_s=round(sum(r['task_total_s'] for r in summary_rows), 3),
        render_s=round(sum(r['render_s'] for r in summary_rows), 3),
        readback_s=round(sum(r['readback_s'] for r in summary_rows), 3),
        wall_s=round(sum(r['wall_s'] for r in summary_rows), 3),
    ))
    out('cost.csv', summary_rows)
    return summary_rows


def save_receipts_zip() -> None:
    """Archive compact Unity metadata/receipts (no dense .rgb buffers or machine paths)."""
    allowed = {'.txt', '.csv', '.json'}
    keep_names = {'charge.csv', 'receivers.txt', 'calibration.txt', 'atlas.txt', 'scene.json', 'failure.txt'}
    entries: dict[str, Path] = {}
    for p in sorted(W.rglob('*')):
        if not p.is_file():
            continue
        if p.name in keep_names or (p.name.startswith('binary-') and p.suffix == '.json') or p.name in (
            'noise.json', 'manifest.json', 'p2-plan.json',
        ):
            rel = p.relative_to(W).as_posix()
            entries[rel] = p

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for k, src in sorted(entries.items()):
            assert Path(k).suffix in allowed and not Path(k).is_absolute() and '..' not in Path(k).parts
            data = src.read_bytes()
            assert b':\\' not in data and b'Users/' not in data, f'Absolute path leaked in {k}'
            z.writestr(zipfile.ZipInfo(k), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=7)
    put(D / 'receipts.zip', buf.getvalue())
    print(f'Archived receipts.zip: {len(entries)} entries, {len(buf.getbuffer())} bytes', flush=True)


def write_protocol() -> dict:
    manifest = read(W / 'manifest.json')
    noise = read(W / 'noise.json')
    p2_plan = read(W / 'p2-plan.json') if (W / 'p2-plan.json').is_file() else {}
    src_files = sorted((ROOT / 'mvp').glob('*e41*.py'))
    sources = {f.name: sha(f.read_bytes().replace(b'\r\n', b'\n')) for f in src_files}
    proto = dict(
        experiment='E41-O',
        utc=now(),
        default_policy='E31',
        e40_commit=E40_COMMIT,
        e40_digests=manifest['e40_digests'],
        runtime='Unity 2022.3.62f3c1 URP 14.0.12 Forward+ D3D11 448x256 Hard 7 white Point 9m exposure 1',
        views=VIEWS,
        materials='A original; C E39 sorted even opaque Lit receivers smoothness 0.88 metallic 0.35; D neutral diffuse (P2.5 only)',
        alchemist_C_policy='one cold Unity process per task (matching E40 repair)',
        dedup_key='GT key + material + ordered 7x4 float32 rig bytes SHA-256',
        severe=[SEVERE_RATIO, SEVERE_DELTA],
        frame_tolerance=FRAME_TOL,
        low_signal_multiplier=LOW_SIGNAL_MULT,
        depth_tolerance_rule='same receiver ID and |z_proj - z_train| <= mult * max(0.01, 0.005 * z_proj), mult in {0.5, 1.0, 2.0}',
        noise=dict(
            cold_starts=noise['cold_starts'],
            levels=noise['levels'],
            measured_max_abs=noise['measured_max_abs'],
            tie=noise['tie'],
        ),
        counts=manifest['counts'],
        p2_counts=dict(
            comparisons=len(p2_plan.get('comparisons', [])),
            dim_states=p2_plan.get('dim_state_count', 0),
            dim_gts=p2_plan.get('dim_gt_count', 0),
            material_replay_states=p2_plan.get('material_replay_state_count', 0),
            material_replay_gts=p2_plan.get('material_replay_gt_count', 0),
        ),
        earlier_probe_returns=manifest['earlier_probe_returns'],
        overlay={k: sha(v) for k, v in overlay().items()},
        sources=sources,
        e40_readonly_verified=True,
    )
    save(D / 'protocol.json', proto)
    return proto


def rebuild_index() -> None:
    src = sorted((ROOT / 'mvp').glob('*e41*.py'))
    out('source-index.csv', [
        dict(path=p.relative_to(ROOT).as_posix(), sha256_lf=sha(p.read_bytes().replace(b'\r\n', b'\n')))
        for p in src
    ])
    lines = [
        f'{digest(p)}  {p.relative_to(D).as_posix()}\n'
        for p in sorted(D.rglob('*'))
        if p.is_file() and p.name != 'hashes.txt'
    ]
    put(D / 'hashes.txt', ''.join(lines).encode('utf-8'))
    print(f'Indexed {len(lines)} artifacts in docs/blackbox-e41-o/hashes.txt', flush=True)


def finalize_artifacts() -> None:
    account_costs()
    save_receipts_zip()
    write_protocol()
    rebuild_index()


if __name__ == '__main__':
    finalize_artifacts()
