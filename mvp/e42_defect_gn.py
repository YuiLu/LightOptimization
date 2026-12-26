"""E42-O Inexact Gauss-Newton Defect Correction (Native URP Residual + Material-Free Proxy Jacobian).

Solves the damped IRLS Gauss-Newton system directly against the live native Unity renderer:
    (J_proxy^T W J_proxy + lam * diag(J_proxy^T W J_proxy)) * delta = -J_proxy^T W r_native
  - True native residual r_native: 1 live Unity render (3 cameras, ~40ms) -> exact URP fixed point.
  - Analytical/proxy Jacobian J_proxy: 0 Unity renders -> ~20x fewer renders than finite-diff LM.
  - Includes Native-Residual Second-Order Dipole Split check when a dead slot (<0.30) coexists
    with nonzero native residual, strictly accepted only when native URP loss drops by > 8%.
"""
import json
import mmap
import os
import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np
import torch

from blackbox_e38_o_x_host import EXP
from e40_base import E, ROOT, T, W, read
from e40_solve import P, host, overlay as e40_overlay, staged
from e42_proxy import HI_I, LO_I, N_PIX, PROFILES_BOUNDS, MultiViewMatFreeProxy
from e42_solver import DEFAULT_WORK, arr_to_rig, hungarian_dist, make_censored_target, rig_to_arr

LIVE_RENDER_CS = r'''
            private static void Iter3Eval(Snapshot scene, E32Task t, string dir)
            {
                int chCount = t.x_samples.Length * 3;
                int headerBytes = 128;
                int totalBytes = headerBytes + chCount * 4;
                var path = Path.Combine(dir, "eval.bin");
                using (var stream = new FileStream(path, FileMode.Create, FileAccess.ReadWrite, FileShare.ReadWrite))
                    stream.SetLength(totalBytes);
                using var map = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, totalBytes);
                using var m = map.CreateViewAccessor();
                var timer = Stopwatch.StartNew();
                var buf = new float[chCount];
                var rig = new Lamp[7];
                int queries = 0;
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                m.Write(0, 1);
                while (timer.Elapsed.TotalSeconds < 600) {
                    int flag = m.ReadInt32(0);
                    if (flag == 3) { File.WriteAllText(Path.Combine(dir, "queries.txt"), queries.ToString()); return; }
                    if (flag != 2) { System.Threading.Thread.Sleep(1); continue; }
                    int mask = 0;
                    for (int i = 0; i < 7; i++) {
                        int j = 8 + i * 16;
                        var p = new Vector3(m.ReadSingle(j), m.ReadSingle(j + 4), m.ReadSingle(j + 8));
                        float intensity = m.ReadSingle(j + 12);
                        rig[i] = new Lamp { p = p, intensity = intensity };
                        if (scene.Free(p)) mask |= 1 << i;
                    }
                    m.Write(4, mask);
                    if (mask == 127) {
                        var raw = scene.Capture(rig, LightShadows.Hard);
                        for (int k = 0; k < t.x_samples.Length; k++) {
                            int pix = t.x_samples[k];
                            buf[3 * k]     = raw[3 * pix];
                            buf[3 * k + 1] = raw[3 * pix + 1];
                            buf[3 * k + 2] = raw[3 * pix + 2];
                        }
                        m.WriteArray(headerBytes, buf, 0, chCount);
                        queries++;
                    }
                    m.Write(0, 1);
                    timer.Restart();
                }
                throw new TimeoutException("Iter3Eval client timed out.");
            }
'''


def defect_gn_overlay():
    src = e40_overlay()
    code = src[EXP].decode()
    a1 = 'case "physics39": E39Physics(scene,dir); break;'
    assert code.count(a1) == 1
    code = code.replace(a1, a1 + '\n                                case "iter3eval": Iter3Eval(scene,task,dir); break;')
    a2 = 'private static void E39Physics('
    assert code.count(a2) == 1
    code = code.replace(a2, LIVE_RENDER_CS + '\n            ' + a2)
    src[EXP] = code.encode()
    return src


def huber_eval(lin_flat, log_tgt_flat, unsat_flat, tau=0.06, delta=0.25):
    r = torch.log1p(lin_flat.clamp_min(0.0) / tau) - log_tgt_flat
    r = torch.where(unsat_flat, r, r.clamp_max(0.0))
    d2 = delta * delta
    root = torch.sqrt(1.0 + (r * r) / d2)
    loss = float((d2 * (root - 1.0)).mean())
    w_irls = 1.0 / root
    return loss, r, w_irls


def matfree_proxy_jacobian(proxy_sub, pos, pw, lin_nat_sub, tau=0.06, sigma_deg=3.0, tau_r=0.035, eps_p=0.015):
    """Compute (M_sub, 28) Jacobian of log1p(I/tau) wrt [x, y, z, log_I] using Material-Free proxy + native denom."""
    k_lamps = len(pos)
    with torch.no_grad():
        contrib = proxy_sub.lamp_contributions(pos, pw, sigma_deg=sigma_deg, tau_r=tau_r)
        inv_denom = 1.0 / (lin_nat_sub.clamp_min(0.0) + tau)
        j_mat = torch.empty((lin_nat_sub.numel(), 4 * k_lamps), dtype=torch.float32)

        for k in range(k_lamps):
            j_mat[:, 4 * k + 3] = (contrib[:, k] * inv_denom).reshape(-1)
            probes = pos[k:k+1].repeat(6, 1)
            for ax in range(3):
                probes[2 * ax, ax] += eps_p
                probes[2 * ax + 1, ax] -= eps_p
            pc = proxy_sub.lamp_contributions(probes, pw[k:k+1].repeat(6), sigma_deg=sigma_deg, tau_r=tau_r)
            for ax in range(3):
                d_i = (pc[:, 2 * ax] - pc[:, 2 * ax + 1]) / (2.0 * eps_p)
                j_mat[:, 4 * k + ax] = (d_i * inv_denom).reshape(-1)
    return j_mat


def native_dipole_proposals(ps, pos_np, pw_np, lin_cur, lt_sub, un_sub, lo, hi, tau=0.06, delta=0.25):
    """Second-Order Dipole Split Certificate driven by the exact native URP residual."""
    pos = torch.from_numpy(pos_np)
    pw = torch.from_numpy(pw_np)
    lo_t, hi_t = torch.from_numpy(lo), torch.from_numpy(hi)

    slot = int(np.argmin(pw_np))
    other = [j for j in range(len(pw_np)) if j != slot and pw_np[j] > 0.35]
    if not other:
        return []

    with torch.no_grad():
        lin_s = lin_cur[::2]
        lt_s = lt_sub.reshape_as(lin_s)
        un_s = un_sub.reshape_as(lin_s)
        m3 = float(lin_s.numel())
        r = torch.log1p(lin_s.clamp_min(0.0) / tau) - lt_s
        r_eff = torch.where(un_s, r, r.clamp_max(0.0))
        dloss_dr = (r_eff * torch.rsqrt(1.0 + (r_eff / delta).square())) / m3
        g_nat = torch.where(un_s | (r < 0.0), dloss_dr / (lin_s.clamp_min(0.0) + tau), torch.zeros_like(r))

        axes = torch.tensor([
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [0.7071, 0.7071, 0.0], [0.7071, -0.7071, 0.0],
            [0.7071, 0.0, 0.7071], [0.7071, 0.0, -0.7071],
            [0.0, 0.7071, 0.7071], [0.0, 0.7071, -0.7071],
        ], dtype=torch.float32)

        base_c = ps.lamp_contributions(pos, pw, sigma_deg=3.0, tau_r=0.035)
        eps_probe = 0.12
        probe_pos, probe_pw, meta = [], [], []
        for m in other:
            pm = pos[m]
            wm = float(pw[m])
            for ax in axes:
                probe_pos.append((pm + eps_probe * ax).clamp(lo_t + 1e-3, hi_t - 1e-3))
                probe_pos.append((pm - eps_probe * ax).clamp(lo_t + 1e-3, hi_t - 1e-3))
                probe_pw.append(wm)
                probe_pw.append(wm)
                meta.append((m, ax))

        p_pos_t = torch.stack(probe_pos, dim=0)
        p_pw_t = torch.tensor(probe_pw, dtype=torch.float32)
        p_contribs = [ps.lamp_contributions(p_pos_t[i0:i0+36], p_pw_t[i0:i0+36], sigma_deg=3.0, tau_r=0.035)
                      for i0 in range(0, len(p_pos_t), 36)]
        p_contrib = torch.cat(p_contribs, dim=1)

        best_per_m = {}
        for idx_c, (m, ax) in enumerate(meta):
            d2_c = 0.5 * (p_contrib[:, 2 * idx_c] + p_contrib[:, 2 * idx_c + 1]) - base_c[:, m]
            sc = float((g_nat * d2_c).sum())
            if m not in best_per_m or sc < best_per_m[m][0]:
                best_per_m[m] = (sc, ax)

        ranked = sorted(best_per_m.items(), key=lambda kv: kv[1][0])
        top_m = [m for m, _ in ranked[:2]]
        heaviest = max(other, key=lambda j: float(pw_np[j]))
        if pw_np[slot] < 0.25 and pw_np[heaviest] > 2.2 and heaviest not in top_m:
            top_m.append(heaviest)

        proposals = []
        for m in top_m:
            sc, ax = best_per_m[m]
            pm = pos[m]
            w_half = max(float(pw[m]) * 0.5, LO_I)
            p1 = (pm + 0.16 * ax).clamp(lo_t + 1e-3, hi_t - 1e-3)
            p2 = (pm - 0.16 * ax).clamp(lo_t + 1e-3, hi_t - 1e-3)
            if float(torch.norm(p1 - p2)) < 0.06:
                continue
            keep = [j for j in range(len(pw_np)) if j not in (slot, m)]
            new_pos = np.vstack([pos_np[keep], p1.numpy()[None], p2.numpy()[None]]).astype(np.float32)
            new_pw = np.concatenate([pw_np[keep], np.array([w_half, w_half], dtype=np.float32)])
            proposals.append((m, sc, new_pos, new_pw))
    return proposals


def run_defect_gn_for_scene(scene_name, mat, items, cache_dir, work_root, max_iters=22, tau=0.06, delta=0.25):
    os.chdir(ROOT)
    pf = MultiViewMatFreeProxy(scene_name, mat, cache_dir=cache_dir)
    ps = pf.subset(stride=2)
    lo = np.array(PROFILES_BOUNDS[scene_name][0], dtype=np.float32)
    hi = np.array(PROFILES_BOUNDS[scene_name][1], dtype=np.float32)

    samples = np.concatenate([pf.ids_list[i] + i * N_PIX for i in range(3)]).tolist()
    ch_count = len(samples) * 3
    header_bytes = 128

    work = Path(work_root) / f'{scene_name}-{mat}-{int(time.time())}'
    work.mkdir(parents=True, exist_ok=True)
    ack = work / scene_name / 'live' / 'eval.bin'
    status = []

    def launch():
        try:
            host.jobs(work, scene_name, 'iter3eval', [host.cfg(scene_name, 'live', mat, T, x_samples=samples)])
        except BaseException as e:
            status.append(e)

    out_results = {}
    with staged(P, defect_gn_overlay()):
        th = threading.Thread(target=launch)
        th.start()
        t0 = time.monotonic()
        while not (ack.exists() and ack.stat().st_size >= header_bytes + ch_count * 4):
            if not th.is_alive() or time.monotonic() - t0 > 180:
                raise RuntimeError(f'Iter3Eval startup failed: {status}')
            time.sleep(0.01)
        time.sleep(0.25)
        try:
            with ack.open('r+b') as f, mmap.mmap(f.fileno(), header_bytes + ch_count * 4) as ch:
                while ch[0] != 1:
                    if not th.is_alive():
                        raise RuntimeError(f'Iter3Eval exited early: {status}')
                    time.sleep(0.001)

                def eval_native(pos_np, pow_np):
                    arr7 = np.column_stack([pos_np, pow_np]).astype('<f4')
                    ch[8:120] = arr7.tobytes()
                    ch[0:4] = struct.pack('<i', 2)
                    while ch[0] != 1:
                        if not th.is_alive():
                            raise RuntimeError(f'Iter3Eval exited during query: {status}')
                        time.sleep(0.0005)
                    mask = struct.unpack('<i', ch[4:8])[0]
                    if mask != 127:
                        return False, None
                    raw = np.frombuffer(ch[header_bytes:header_bytes + ch_count * 4], dtype='<f4').copy()
                    return True, torch.from_numpy(raw).reshape(30000, 3)

                for km, rec in items:
                    k = km.rsplit('-', 1)[0]
                    t_s = time.perf_counter()
                    y_full = np.fromfile(W / f'online/p0/targets/{k}-{mat}-3.rgb', '<f4').reshape(3, N_PIX, 3)
                    y_disp = np.concatenate([y_full[i, pf.ids_list[i]] for i in range(3)], axis=0)
                    lt_full, un_full = make_censored_target(y_disp, tau=tau)
                    lt_flat, un_flat = lt_full.reshape(-1), un_full.reshape(-1)
                    lt_sub, un_sub = lt_full[::2].reshape(-1), un_full[::2].reshape(-1)

                    arr0 = rig_to_arr(rec['rig'])
                    pos = np.clip(arr0[:, :3].copy(), lo + 1e-4, hi - 1e-4)
                    pw = np.clip(arr0[:, 3].copy(), LO_I, HI_I)

                    ok, lin0 = eval_native(pos, pw)
                    if not ok:
                        rng = np.random.default_rng(7)
                        mask_cur = struct.unpack('<i', ch[4:8])[0]
                        for bi in range(7):
                            if mask_cur & (1 << bi):
                                continue
                            orig = pos[bi].copy()
                            for rad in [0.05, 0.10, 0.18, 0.30, 0.50, 0.80]:
                                found = False
                                for _ in range(16):
                                    d_v = rng.normal(size=3).astype(np.float32)
                                    d_v /= max(np.linalg.norm(d_v), 1e-8)
                                    pos[bi] = np.clip(orig + rad * d_v, lo + 1e-4, hi - 1e-4)
                                    ok, lin0 = eval_native(pos, pw)
                                    if struct.unpack('<i', ch[4:8])[0] & (1 << bi):
                                        found = True
                                        break
                                if found:
                                    break
                        ok, lin0 = eval_native(pos, pw)
                    assert ok, f'Initial rig illegal for {km}'
                    cur_loss, _, _ = huber_eval(lin0.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                    init_loss = cur_loss
                    lin_cur = lin0
                    n_evals, n_acc = 1, 0

                    def run_lm_loop(p_in, w_in, lin_in, loss_in, iters_n, lam0=0.05):
                        nonlocal n_evals, n_acc
                        p_c, w_c, l_c, f_c = p_in.copy(), w_in.copy(), lin_in, loss_in
                        lam = lam0
                        for _it in range(iters_n):
                            _, r_sub, w_sub = huber_eval(l_c[::2].reshape(-1), lt_sub, un_sub, tau=tau, delta=delta)
                            active_mask = (un_sub | (r_sub < 0.0)).float()
                            sw = w_sub * active_mask
                            eps_cur = 0.015 if f_c > 3e-4 else 0.006
                            j_mat = matfree_proxy_jacobian(ps, torch.from_numpy(p_c), torch.from_numpy(w_c),
                                                           l_c[::2], tau=tau, eps_p=eps_cur)
                            jw = j_mat * sw[:, None]
                            h_mat = (jw.T @ j_mat).double().numpy()
                            g_vec = (jw.T @ r_sub).double().numpy()
                            diag_h = np.maximum(np.diag(h_mat), 1e-6)

                            accepted = False
                            for _try in range(7):
                                h_damp = h_mat + lam * np.diag(diag_h) + 1e-5 * np.eye(28)
                                try:
                                    step = -np.linalg.solve(h_damp, g_vec)
                                except np.linalg.LinAlgError:
                                    lam *= 5.0
                                    continue
                                step_mat = step.reshape(7, 4)
                                p_norm = np.linalg.norm(step_mat[:, :3], axis=1, keepdims=True)
                                step_mat[:, :3] *= np.minimum(1.0, 0.18 / np.maximum(p_norm, 1e-12))
                                step_mat[:, 3] = np.clip(step_mat[:, 3], -0.30, 0.30)

                                pos_try = np.clip(p_c + step_mat[:, :3].astype(np.float32), lo + 1e-4, hi - 1e-4)
                                pw_try = np.clip(w_c * np.exp(step_mat[:, 3].astype(np.float32)), LO_I, HI_I)
                                ok_try, lin_try = eval_native(pos_try, pw_try)
                                n_evals += 1
                                if ok_try:
                                    loss_try, _, _ = huber_eval(lin_try.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                                    if loss_try < f_c - 1e-7:
                                        p_c, w_c, l_c, f_c = pos_try, pw_try, lin_try, loss_try
                                        lam = max(lam * 0.4, 2e-3)
                                        n_acc += 1
                                        accepted = True
                                        break
                                lam = min(lam * 4.0, 1e4)
                            if not accepted:
                                break
                        return p_c, w_c, l_c, f_c

                    pos, pw, lin_cur, cur_loss = run_lm_loop(pos, pw, lin_cur, cur_loss, max_iters, lam0=0.05)

                    n_nat_split = 0
                    if float(pw.min()) < 0.30 and cur_loss > 1.5e-5:
                        props = native_dipole_proposals(ps, pos, pw, lin_cur, lt_sub, un_sub, lo, hi, tau=tau, delta=delta)
                        for _m_id, _sc, p_sp, w_sp in props:
                            ok_sp, lin_sp = eval_native(p_sp, w_sp)
                            n_evals += 1
                            if not ok_sp:
                                continue
                            f_sp, _, _ = huber_eval(lin_sp.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                            p_sp, w_sp, lin_sp, f_sp = run_lm_loop(p_sp, w_sp, lin_sp, f_sp, 18, lam0=0.08)
                            if f_sp < cur_loss * 0.92:
                                pos, pw, lin_cur, cur_loss = p_sp, w_sp, lin_sp, f_sp
                                n_nat_split += 1
                                pos, pw, lin_cur, cur_loss = run_lm_loop(pos, pw, lin_cur, cur_loss, 10, lam0=0.02)
                                break

                    out_arr = np.column_stack([pos, pw]).astype(np.float32)
                    out_results[km] = dict(
                        rig=arr_to_rig(out_arr),
                        init_nat_loss=init_loss,
                        final_nat_loss=cur_loss,
                        nat_evals=n_evals,
                        accepted=n_acc,
                        nat_splits=n_nat_split,
                        defect_s=time.perf_counter() - t_s,
                        seconds=rec['seconds'] + (time.perf_counter() - t_s),
                    )
                    print(f'  [E42-GN {km:20s}] natLoss {init_loss:.5f} -> {cur_loss:.5f} | acc={n_acc:2d} nspl={n_nat_split} cams={n_evals*3:3d}', flush=True)

                ch[:4] = struct.pack('<i', 3)
        finally:
            th.join()
        if status:
            raise status[0]
    return out_results


def refine_solutions(sol_path, out_path=None, cache_dir=None, work_root=None):
    sol_path = Path(sol_path)
    cache_dir = Path(cache_dir) if cache_dir else (DEFAULT_WORK / 'proxy_cache')
    work_root = Path(work_root) if work_root else (DEFAULT_WORK / 'defect_work')
    out_path = Path(out_path) if out_path else (DEFAULT_WORK / 'e42_gn_solutions.json')
    sols = json.loads(sol_path.read_text())
    gt = read(E / 'rigs.json')

    by_sm = {}
    for km, rec in sols.items():
        k, m = km.rsplit('-', 1)
        by_sm.setdefault((k.split('-')[0], m), []).append((km, rec))

    all_out = {}
    for (s, m), items in sorted(by_sm.items()):
        res = run_defect_gn_for_scene(s, m, items, cache_dir=cache_dir, work_root=work_root)
        for km, r in res.items():
            k = km.rsplit('-', 1)[0]
            d_max, d_mean, _ = hungarian_dist(rig_to_arr(r['rig'])[:, :3], rig_to_arr(gt[k]['rig'])[:, :3])
            r['d_max'] = d_max
            r['d_mean'] = d_mean
            all_out[km] = r

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_out, indent=2))
    return out_path


if __name__ == '__main__':
    refine_solutions(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
