"""E41-O shared constants, I/O, and frozen E40 dependency helpers.

Read-only with respect to docs/blackbox-e40-o/ and tmp/e40-o/.
All E41-O work goes under tmp/e41-o/ and docs/blackbox-e41-o/.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from e39_replay import ROOT, read, rows, sha, W as E39_W, D as E39_D
from e40_base import (
    D as E40_D,
    W as E40_W,
    SCENES,
    CLASSES,
    KEYS,
    T,
    H,
    N,
    tag,
    charge,
    digest,
    encode,
    now,
)

W = ROOT / 'tmp/e41-o'
D = ROOT / 'docs/blackbox-e41-o'
E40_COMMIT = '5b25430a8347a7c7cb2a8576def1dde92155facf'
VIEWS = list(T) + list(H)  # [0, 5, 6, 3, 4] -> V0, T1, T2, V3, V4
VIEW_NAMES = {0: 'V0', 5: 'T1', 6: 'T2', 3: 'V3', 4: 'V4'}
HEIGHT, WIDTH = 256, 448
SEVERE_RATIO = 1.25
SEVERE_DELTA = 0.005
FRAME_TOL = 1e-5
LOW_SIGNAL_MULT = 3.0

GROUPS = [
    ('H-C', 'p0', 'p0', 'C', 'C3', 'H1'),
    ('H-A', 'p0', 'p0', 'A', 'C3', 'H1'),
    ('P1-C3', 'p0', 'p1', 'A', 'C3', 'C3'),
    ('P1-H1', 'p0', 'p1', 'A', 'H1', 'H1'),
]

CORE8_COMPARISONS = [
    ('H-C', 'inside-occluded'),
    ('H-C', 'museum-overlap'),
    ('H-C', 'alchemist-overlap'),
    ('P1-C3', 'museum-occluded'),
    ('P1-C3', 'alchemist-spread'),
    ('P1-C3', 'alchemist-occluded'),
    ('P1-H1', 'inside-occluded'),
    ('P1-H1', 'museum-spread'),
]
CORE9_COMPARISONS = CORE8_COMPARISONS + [('H-A', 'inside-spread')]


def put(p: Path, b: bytes, frozen: bool = False) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if frozen and p.exists():
        assert p.read_bytes() == b, f'Frozen mismatch: {p}'
        return
    tmp = p.with_name(p.name + '.partial')
    with tmp.open('wb') as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def save(p: Path, obj, frozen: bool = False) -> None:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False, default=lambda x: x.tolist()) + '\n'
    put(p, text.encode('utf-8'), frozen=frozen)


def out(name: str, records: list[dict], fields: list[str] | None = None) -> None:
    buf = io.StringIO()
    if fields is None:
        fields = list(dict.fromkeys(k for r in records for k in r))
    assert fields, f'Empty table: {name}'
    writer = csv.DictWriter(buf, fields, lineterminator='\n', extrasaction='raise')
    writer.writeheader()
    writer.writerows(records)
    put(D / name, buf.getvalue().encode('utf-8'))


def csv_rows_bytes(b: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))


def display_curve(linear: np.ndarray) -> np.ndarray:
    """Exact Unity NativeRenderBackend.Display in float64."""
    x = np.asarray(linear, dtype=np.float64)
    u = -np.expm1(-np.maximum(0.0, x))
    return np.where(u <= 0.0031308, 12.92 * u, 1.055 * np.power(np.maximum(u, 0.0031308), 1.0 / 2.4) - 0.055)


def rig_to_f32(lamps: list[dict]) -> np.ndarray:
    return np.array([[l['p'][k] for k in 'xyz'] + [l['intensity']] for l in lamps], dtype='<f4')


def str_to_f32(rig_xyzI: str) -> np.ndarray:
    arr = np.fromstring(rig_xyzI, sep=';', dtype='<f4').reshape(7, 4)
    assert arr.shape == (7, 4) and np.isfinite(arr).all()
    return arr


def f32_to_rig(arr: np.ndarray) -> list[dict]:
    a = np.asarray(arr, dtype='<f4').reshape(7, 4)
    return [dict(p=dict(x=float(r[0]), y=float(r[1]), z=float(r[2])), intensity=float(r[3])) for r in a]


def state_key(key: str, material: str, mat_f32: np.ndarray) -> str:
    a = np.ascontiguousarray(mat_f32, dtype='<f4').reshape(7, 4)
    return f'{key}/{material}/{sha(a.tobytes())}'


def is_severe(ref_val: float | None, test_val: float | None) -> bool:
    if ref_val is None or test_val is None:
        return False
    return bool(test_val > SEVERE_RATIO * ref_val and (test_val - ref_val) > SEVERE_DELTA)


def raw_l2(est: np.ndarray, gt: np.ndarray) -> tuple[float, float, float | None]:
    diff = np.asarray(est, dtype=np.float64) - np.asarray(gt, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    ss = float(np.sum(diff * diff))
    den = float(np.sum(g * g))
    return ss, den, float(np.sqrt(ss / den)) if den > 0.0 else None


def read_frame_5(path: Path, name: str = 'full') -> np.ndarray:
    arr = np.fromfile(path / f'{name}.rgb', '<f4').reshape(-1, N, 3)
    assert np.isfinite(arr).all(), f'Non-finite pixels in {path / name}.rgb'
    return arr


def load_train_samples(scene: str) -> list[np.ndarray]:
    """Return the three 10,000-pixel sample index arrays for V0, T1, T2."""
    out_ids = []
    for v in T:
        with np.load(E39_W / 'V/geometry' / f'{scene}-{v}' / 'surface.npz') as g:
            ids = g['ids'].astype(np.int64)
            assert ids.shape == (10000,)
            out_ids.append(ids)
    return out_ids


def load_e40_gt_rigs() -> dict:
    with zipfile.ZipFile(E40_D / 'evaluation.zip') as ev:
        blob = ev.read('rigs.json')
    assert sha(blob) == read(E40_D / 'protocol.json')['gt_hash']
    return json.loads(blob)


def verify_e40_sealed() -> dict:
    """Verify E39 and E40 hashes and final seals before any E41 work."""
    for folder in (E39_D, E40_D):
        for ln in (folder / 'hashes.txt').read_text(encoding='utf-8').splitlines():
            h, k = ln.split('  ', 1)
            assert digest(folder / k) == h, f'{folder.name}/{k}'
    with zipfile.ZipFile(E40_D / 'solver.zip') as z:
        for ph in ('p0', 'p1'):
            seal_meta = read(E40_D / f'seal-{ph}.json')
            assert sha(z.read(f'{ph}/sealed.json')) == seal_meta['sha256'], ph
    return dict(
        e39_protocol=digest(E39_D / 'protocol.json'),
        e39_hashes=digest(E39_D / 'hashes.txt'),
        e40_protocol=digest(E40_D / 'protocol.json'),
        e40_hashes=digest(E40_D / 'hashes.txt'),
        e40_seal_p0=read(E40_D / 'seal-p0.json')['sha256'],
        e40_seal_p1=read(E40_D / 'seal-p1.json')['sha256'],
        e40_gt_hash=read(E40_D / 'protocol.json')['gt_hash'],
    )


def pair_arms(group: str, key: str) -> tuple[str, str, str]:
    """Return (ref_id, test_id, material) for a comparison (group, key)."""
    for g, p_ref, p_test, mat, m_ref, m_test in GROUPS:
        if g == group:
            return tag(p_ref, key, mat, m_ref), tag(p_test, key, mat, m_test), mat
    raise KeyError(group)


def all_comparisons() -> list[dict]:
    items = []
    for g, p_ref, p_test, mat, m_ref, m_test in GROUPS:
        for k in KEYS:
            items.append(dict(
                group=g,
                key=k,
                scene=k.split('-')[0],
                fixture=k.split('-')[1],
                material=mat,
                ref_id=tag(p_ref, k, mat, m_ref),
                test_id=tag(p_test, k, mat, m_test),
                ref_phase=p_ref,
                test_phase=p_test,
                ref_method=m_ref,
                test_method=m_test,
                in_core8=(g, k) in CORE8_COMPARISONS,
                in_core9=(g, k) in CORE9_COMPARISONS,
            ))
    return items
