"""Generate same-exposure diagnostic plates, backprojection overlays, trajectory curves,
and material-replay comparisons under docs/blackbox-e41-o/examples/.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from e41_base import (
    CORE9_COMPARISONS,
    D,
    HEIGHT,
    N,
    SCENES,
    T,
    VIEWS,
    W,
    WIDTH,
    display_curve,
    read,
    read_frame_5,
    rows,
)
from e41_p2 import load_dim_bundle, load_scene_geometry, project_roi_to_train

OUT = D / 'examples'


@lru_cache(None)
def face(size: int, bold: bool = False):
    for name in (('segoeuib.ttf', 'msyhbd.ttc') if bold else ('segoeui.ttf', 'msyh.ttc')):
        p = Path('C:/Windows/Fonts') / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def to_pil(disp_rgb: np.ndarray) -> Image.Image:
    arr = np.clip(np.rint(255.0 * disp_rgb.reshape(HEIGHT, WIDTH, 3)[::-1]), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def overlay_pixels(
    disp_rgb: np.ndarray,
    pixel_groups: list[tuple[np.ndarray, tuple[int, int, int], int]],
) -> Image.Image:
    """Draw highlighted pixels (with small 2x2 or 3x3 markers for visibility) on top of a display image."""
    img = to_pil(disp_rgb).copy()
    arr = np.array(img)
    for pix_idx, color, radius in pixel_groups:
        if len(pix_idx) == 0:
            continue
        ys = (HEIGHT - 1) - (pix_idx // WIDTH)
        xs = pix_idx % WIDTH
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                yy = np.clip(ys + dy, 0, HEIGHT - 1)
                xx = np.clip(xs + dx, 0, WIDTH - 1)
                arr[yy, xx] = color
    return Image.fromarray(arr)


def make_plate(filename: str, title: str, caption: str, grid: list[list[tuple[str, Image.Image]]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = len(grid[0])
    w = cols * 464 + 32
    h = len(grid) * 312 + 116
    panel = Image.new('RGB', (w, h), '#101a26')
    d = ImageDraw.Draw(panel)
    d.text((24, 18), 'E41-O  /  ' + title, fill='#f7f8f7', font=face(24, True))
    d.text((24, 56), caption, fill='#b5c9d9', font=face(16, False))
    for r_i, row in enumerate(grid):
        for c_i, (label, img) in enumerate(row):
            x = 24 + c_i * 464
            y = 98 + r_i * 312
            d.text((x, y), label, font=face(15, True), fill='#85dcce' if c_i == 0 else '#d6e3ed')
            panel.paste(img, (x, y + 28))
    panel.save(OUT / filename, optimize=True)


def locate_p2_dim_dir(state_sig: str, states: dict) -> Path:
    st = states[state_sig]
    sc, mat, sid = st['scene'], st['material'], st['state_id']
    root = W / 'p2-dim'
    if sc == 'alchemist' and mat == 'C':
        return root / f'p2dim-{sc}-{mat}-{sid}' / sid
    for p in sorted(root.glob(f'p2dim-{sc}-{mat}*/{sid}')):
        if (p / 'complete').is_file():
            return p
    raise FileNotFoundError(f'Missing p2-dim dir for {sid} ({state_sig})')


def locate_p2_gt_dir(key: str, mat: str) -> Path:
    sc = key.split('-')[0]
    sid = f'gt-{key}-{mat}'
    root = W / 'p2-gt'
    if sc == 'alchemist' and mat == 'C':
        return root / f'p2gt-{sc}-{mat}-{sid}' / sid
    for p in sorted(root.glob(f'p2gt-{sc}-{mat}*/{sid}')):
        if (p / 'complete').is_file():
            return p
    raise FileNotFoundError(f'Missing p2-gt dir for {key} {mat}')


def locate_p2_mat_dir(state_sig: str, rep_m: str, states: dict) -> Path:
    st = states[state_sig]
    sc, sid = st['scene'], f'{st["state_id"]}-{rep_m}'
    root = W / 'p2-mat'
    for p in sorted(root.glob(f'p2mr-{sc}-{rep_m}*/{sid}')):
        if (p / 'complete').is_file():
            return p
    raise FileNotFoundError(f'Missing p2-mat dir for {sid}')


def locate_p2_mrgt_dir(key: str, rep_m: str) -> Path:
    sc = key.split('-')[0]
    sid = f'mrgt-{key}-{rep_m}'
    root = W / 'p2-mat'
    for p in sorted(root.glob(f'p2mrgt-{sc}-{rep_m}*/{sid}')):
        if (p / 'complete').is_file():
            return p
    raise FileNotFoundError(f'Missing p2-mrgt dir for {key} {rep_m}')


def render_severe_case_plates() -> list[str]:
    states = read(W / 'states.json')
    rois = read(W / 'p2-rois.json')
    cov_by_gk = {(r['group'], r['pair_role'], r['key']): r for r in rows(D / 'coverage.csv')}
    cr_by_gk = {(r['group'], r['key']): r for r in rows(D / 'crossings.csv')}
    geom_cache = {s: load_scene_geometry(s) for s in SCENES}

    created = []
    for g, k in CORE9_COMPARISONS:
        info = rois[f'{g}|severe|{k}']
        cov = cov_by_gk[g, 'severe', k]
        cr = cr_by_gk[g, k]
        sc, mat = info['scene'], info['material']
        ev_view = int(info['event_view'])
        ev_vi = VIEWS.index(ev_view)
        roi_pix = np.array(info['roi_pix'], dtype=np.int64)
        tracked_arm = info['tracked_arm']
        other_arm = 'ref' if tracked_arm == 'test' else 'test'

        gt_full, _, gt_resp = load_dim_bundle(locate_p2_gt_dir(k, mat))
        prev_full, _, prev_resp = load_dim_bundle(locate_p2_dim_dir(info['prev_sig'], states))
        ev_full, _, ev_resp = load_dim_bundle(locate_p2_dim_dir(info['event_sig'], states))
        L_sig = info[f'L_{tracked_arm}_sig']
        R_sig = info[f'R_{tracked_arm}_sig']
        L_full, _, _ = load_dim_bundle(locate_p2_dim_dir(L_sig, states))
        R_full, _, _ = load_dim_bundle(locate_p2_dim_dir(R_sig, states))
        other_ev_sig = info[f'{other_arm}_event_sig']
        other_full, _, _ = load_dim_bundle(locate_p2_dim_dir(other_ev_sig, states))

        focus_slot = int(cov['focus_slot'])
        focus_j = focus_slot - 1

        # Backproject ROI onto V0, T1, T2
        sq_prev = np.sum((prev_full[ev_vi] - gt_full[ev_vi]) ** 2, axis=1)
        sq_ev = np.sum((ev_full[ev_vi] - gt_full[ev_vi]) ** 2, axis=1)
        delta_sq = (sq_prev - sq_ev) if info['roi_mode'] == 'ref_decrease' else (sq_ev - sq_prev)
        w_pix = np.maximum(delta_sq[roi_pix], 1e-12)
        proj = project_roi_to_train(geom_cache[sc], ev_view, roi_pix, w_pix)

        # Row 1: GT, Before, Onset, L / R (same exposure!)
        w_onset_str = cr['sustained_severe_W_cam'] if cr['sustained_severe_W_cam'] != 'NA' else cr['first_severe_W_cam']
        w_onset_lbl = f'{float(w_onset_str):.3f}' if w_onset_str != 'NA' else 'NA'
        row1 = [
            (f'GT  V{ev_view}  (mat {mat})', to_pil(display_curve(gt_full[ev_vi]))),
            (f'{tracked_arm.upper()} {info["prev_tp"]}  (before)', to_pil(display_curve(prev_full[ev_vi]))),
            (f'{tracked_arm.upper()} {info["event_tp"]}  (onset, W={w_onset_lbl})',
             to_pil(display_curve(ev_full[ev_vi]))),
            (f'{tracked_arm.upper()} R  (R Raw: ref={float(cr["ref_R_raw"]):.3f}, test={float(cr["test_R_raw"]):.3f})',
             to_pil(display_curve(R_full[ev_vi]))),
        ]

        # Row 2: Focus-slot 50%-dim resp at Onset, L vs Onset, |Onset-GT| abs err, ROI overlay
        err_abs = np.abs(ev_full[ev_vi] - gt_full[ev_vi])
        roi_img = overlay_pixels(display_curve(ev_full[ev_vi]), [(roi_pix, (0, 240, 255), 1)])
        row2 = [
            (f'Slot {focus_slot} 50%-dim resp at {info["event_tp"]} (ROI msq={float(cov["held_roi_lamp_msq"]):.2e})',
             to_pil(display_curve(np.abs(ev_resp[focus_j, ev_vi])))),
            (f'{tracked_arm.upper()} L  (L Raw: ref={float(cr["ref_L_raw"]):.3f}, test={float(cr["test_L_raw"]):.3f})',
             to_pil(display_curve(L_full[ev_vi]))),
            (f'|{tracked_arm.upper()} {info["event_tp"]} - GT| linear abs err', to_pil(display_curve(err_abs))),
            (f'Fixed {len(roi_pix)}-px ROI ({info["roi_mode"]})', roi_img),
        ]

        # Row 3: V0, T1, T2 backprojection overlays + other arm at onset
        row3 = []
        for ti, (tv, vname) in enumerate(((0, 'V0'), (5, 'T1'), (6, 'T2'))):
            pv = proj['per_view'][tv]
            vis_px = pv['vis_proj_pixels']
            hit_px = pv['hit_proj_pixels']
            # Non-visible in-frustum pixels (occluded or receiver mismatch) in red
            all_f_px = pv['proj_idx']
            vis_mask = pv['vis_mask']
            # Mark in-frustum non-visible in red, visible non-sampled in yellow, visible+sampled in bright green
            not_vis_px = np.unique(all_f_px[(~vis_mask) & (all_f_px > 0)])
            vis_only_px = np.setdiff1d(vis_px, hit_px)
            img_tv = overlay_pixels(
                display_curve(ev_full[ti]),
                [
                    (not_vis_px, (220, 60, 60), 1),
                    (vis_only_px, (255, 220, 40), 1),
                    (hit_px, (40, 255, 110), 2),
                ],
            )
            row3.append((
                f'{vname} proj: vis={pv["vis_1x_w"]:.2f}, hit={pv["sample_hit_1x_w"]:.2f} (n={len(hit_px)})',
                img_tv,
            ))
        row3.append((
            f'{other_arm.upper()} arm at {info["event_tp"]} (V{ev_view} contrast)',
            to_pil(display_curve(other_full[ev_vi])),
        ))

        fname = f'{g}-{k}.png'
        caption = (
            f'{g}  |  {k}  (mat {mat})  |  mode={info["roi_mode"]}  |  V{ev_view}  |  '
            f'slot(E={cov["max_energy_slot"]}, drop={cov["max_error_drop_slot"]}, moved={cov["moved_slots"] or "-"})  |  '
            f'3-view union vis={float(cov["union_vis_1x_w"]):.2f}, hit={float(cov["union_sample_hit_1x_w"]):.2f}  |  '
            f'green=vis+sampled, yellow=vis-only, red=occluded'
        )
        make_plate(fname, f'{g}  /  {k}  /  V{ev_view}', caption, [row1, row2, row3])
        created.append(fname)
    return created


def render_material_replay_plate() -> str:
    """3-row x 3-col plate for the 3 H-C severe cases at onset across C, A, D (H1 vs GT)."""
    states = read(W / 'states.json')
    rois = read(W / 'p2-rois.json')
    mr = {(r['key'], r['timepoint'], r['replay_material']): r
          for r in rows(D / 'material-replay.csv') if r['pair_role'] == 'severe'}

    grid = []
    for k in ('inside-occluded', 'museum-overlap', 'alchemist-overlap'):
        info = rois[f'H-C|severe|{k}']
        ev_tp = info['event_tp']
        ev_vi = VIEWS.index(int(info['event_view']))
        h1_sig = info['test_event_sig']

        row = []
        for rep_m in ('C', 'A', 'D'):
            r_meta = mr[k, ev_tp, rep_m]
            if rep_m == 'C':
                f = read_frame_5(locate_p2_dim_dir(h1_sig, states), 'full')
            else:
                f = read_frame_5(locate_p2_mat_dir(h1_sig, rep_m, states), 'full')
            sev_str = 'SEVERE' if r_meta['severe'] == 'True' else 'ok'
            lbl = (f'{k}  mat {rep_m} ({sev_str})  '
                   f'C3={float(r_meta["ref_worst"]):.3f} -> H1={float(r_meta["test_worst"]):.3f}')
            row.append((lbl, to_pil(display_curve(f[ev_vi]))))
        grid.append(row)

    fname = 'material-replay-HC.png'
    make_plate(
        fname,
        'Material Replay (C -> A / D) at Onset  /  3 H-C Severe Cases',
        'Fixed rigs, cameras, and exposure. Same onset state rendered under glossy C, original A, and neutral diffuse D.',
        grid,
    )
    return fname


def render_trajectory_grid() -> str:
    """3x3 grid of dual-arm worst Raw curves across cameras_net for the 9 core severe comparisons."""
    aligned = {}
    for r in rows(D / 'aligned-events.csv'):
        if r['axis'] == 'cameras_net' and r['comparable'] == 'True':
            aligned.setdefault((r['group'], r['key']), []).append(r)
    crossings = {(r['group'], r['key']): r for r in rows(D / 'crossings.csv')}

    pw, ph = 520, 310
    pad_x, pad_y = 24, 24
    header_h = 92
    canvas = Image.new('RGB', (3 * pw + 4 * pad_x, header_h + 3 * ph + 4 * pad_y + 28), '#ffffff')
    d = ImageDraw.Draw(canvas)
    d.text((pad_x, 18), 'E41-O  /  Core 9 Dual-Arm Held-Out Worst Raw Trajectories (cameras_net)',
           fill='#14283b', font=face(26, True))
    d.text((pad_x, 56), 'Blue = Reference (B)   |   Vermilion = Test (W)   |   Dashed gray = common budget end   |   Orange vertical = sustained/first severe onset   |   Dots at right = R',
           fill='#4a657a', font=face(15, False))

    for idx, (g, k) in enumerate(CORE9_COMPARISONS):
        col = idx % 3
        row = idx // 3
        ox = pad_x + col * (pw + pad_x)
        oy = header_h + pad_y + row * (ph + pad_y)
        d.rounded_rectangle((ox, oy, ox + pw, oy + ph), radius=8, fill='#f8fafc', outline='#cbd5e1', width=2)

        evs = sorted(aligned[g, k], key=lambda x: int(x['event_index']))
        cr = crossings[g, k]

        xs = [int(e['axis_value']) for e in evs]
        bs = [float(e['B']) for e in evs]
        ws = [float(e['W']) for e in evs]
        r_B = float(cr['ref_R_raw'])
        r_W = float(cr['test_R_raw'])

        # Plot region inside tile
        px0, py0, px1, py1 = ox + 56, oy + 44, ox + pw - 26, oy + ph - 36
        d.rectangle((px0, py0, px1, py1), fill='#ffffff', outline='#e2e8f0', width=1)

        # Use log1p y-scale if huge dynamic range (e.g. inside-occluded peak 17.0), else linear
        ymax = max(max(bs), max(ws), r_B, r_W) * 1.08
        use_log = ymax > 5.0
        def map_y(val: float) -> float:
            if use_log:
                t = np.log1p(val) / np.log1p(ymax)
            else:
                t = val / max(ymax, 1e-6)
            return py1 - t * (py1 - py0)

        xmax = max(max(xs), 1)
        def map_x(c: float) -> float:
            return px0 + (c / (xmax * 1.07)) * (px1 - px0)

        # Horizontal grid lines
        ticks = [0.0, ymax * 0.25, ymax * 0.5, ymax * 0.75, ymax] if not use_log else [0.0, 0.5, 1.5, 4.0, ymax]
        for tv in ticks:
            yy = map_y(tv)
            d.line((px0, yy, px1, yy), fill='#edf2f7', width=1)
            d.text((px0 - 6, yy), f'{tv:.2f}' if tv < 10 else f'{tv:.1f}', fill='#64748b', font=face(11, False), anchor='rm')

        # Common budget vertical line
        cb_x = map_x(int(cr['common_budget_end_cameras']))
        d.line((cb_x, py0, cb_x, py1), fill='#94a3b8', width=2)

        # Sustained (or first) severe onset vertical line
        onset_str = cr['sustained_severe_cam'] if cr['sustained_severe_cam'] != 'NA' else cr['first_severe_cam']
        if onset_str != 'NA':
            ox_line = map_x(int(onset_str))
            d.line((ox_line, py0, ox_line, py1), fill='#ea580c', width=2)

        # Step curves for B (blue) and W (vermilion)
        def draw_step(vals, color):
            pts = []
            for j in range(len(xs)):
                xx = map_x(xs[j])
                yy = map_y(vals[j])
                if j > 0:
                    pts.append((xx, map_y(vals[j - 1])))
                pts.append((xx, yy))
            if len(pts) >= 2:
                d.line(pts, fill=color, width=3)

        draw_step(bs, '#1d4ed8')
        draw_step(ws, '#dc2626')

        # Mark R endpoints at right edge
        rx = map_x(xmax * 1.04)
        for val, col_c in ((r_B, '#1d4ed8'), (r_W, '#dc2626')):
            ry = map_y(val)
            d.ellipse((rx - 4, ry - 4, rx + 4, ry + 4), fill=col_c, outline='#ffffff', width=1)

        # Title and x-axis labels
        scale_tag = ' [log1p]' if use_log else ''
        d.text((ox + 14, oy + 12), f'{g}  {k}{scale_tag}', fill='#0f172a', font=face(15, True))
        onset_lbl = f'onset={onset_str}' if onset_str != 'NA' else 'R-only'
        d.text((ox + pw - 14, oy + 14), f'{onset_lbl} | L:{float(cr["ref_L_raw"]):.2f}/{float(cr["test_L_raw"]):.2f}',
               fill='#475569', font=face(12, False), anchor='ra')
        d.text((px0, py1 + 6), '0', fill='#64748b', font=face(11, False))
        d.text((map_x(xmax) - 10, py1 + 6), f'{xmax} cams', fill='#64748b', font=face(11, False), anchor='ra')
        d.text((rx, py1 + 6), 'R', fill='#0f172a', font=face(11, True), anchor='ma')

    fname = 'trajectories-core9.png'
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / fname, optimize=True)
    return fname


def run_examples() -> list[str]:
    files = render_severe_case_plates()
    files.append(render_material_replay_plate())
    files.append(render_trajectory_grid())
    print(f'Generated {len(files)} diagnostic figures in docs/blackbox-e41-o/examples/: {files}', flush=True)
    return files


if __name__ == '__main__':
    run_examples()
