"""E44-O Real Honkai: Star Rail Mar7thRoom.unity (StarRail Deferred CRP) Mixed Point+Spot Reconstruction.

Reuses the exact unified Material-Free + Unknown-K + Unknown-Type (Point/Spot) + Native Defect-GN
algorithm (`e44_mixed_solver.py`) directly on real Mar7thRoom.unity under `CRP-PipelineAsset`.
"""
import json
import math
import mmap
import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

ROOT_MVP = Path(__file__).resolve().parent
if str(ROOT_MVP) not in sys.path:
    sys.path.insert(0, str(ROOT_MVP))

from e38_autolight_proxy import display
from e42_proxy import SmoothVisibility
from e42_solver import make_censored_target
from e42_defect_gn import huber_eval
from e43_solver import LO_C, HI_C, HI_R, raw_rel
from e44_mixed_solver import (
    LO_IR, HI_IR, LO_OUT, HI_OUT, build_mixed_dictionary,
    proxy_jacobian_mixed, solve_mixed_proxy,
)
from e44_mar7th_host import (
    HEIGHT, MAR7_BOUNDS, MAR7_CAMS, MAR7_TRAIN_CAMS, MAR7_WORK, N_PIX, WIDTH,
    make_mar7_spec, run_mar7th_job, staged_mar7th_bridge,
)


class Mar7thMatFreeProxy:
    """Adapter exposing `matfree-mar7th-crp.pt` with the MultiViewMatFreeProxy interface."""
    def __init__(self, pt_path, use_shadows=True, stride=1, data=None):
        d = torch.load(pt_path, weights_only=False) if data is None else data
        self._data = d
        self.use_shadows = use_shadows
        self.ids_list = d['ids_list']
        sl = slice(None, None, stride)
        self.x = d['x'][sl]
        self.wo = d['wo'][sl]
        self.dark = d['dark'][sl]
        self.ns = d['ns'][sl]
        self.w_lin = d['w_lin'][sl]
        self.w_ramp = d['w_ramp'][sl]
        self.tau_r = d['tau_r'][sl]
        self.cs = d['cs'][sl]
        self.alp = d['alp'][sl]
        self.cg = d['cg'][sl]
        self.ug = d['ug'][sl]
        self.kap = d['kap'][sl]
        self.knots = d['knots'][sl] if d['knots'].ndim == 2 else d['knots']
        self.cube = d['cube'][sl]
        side = int(round(math.sqrt(self.cube.shape[-1] // 6)))
        self._vis = SmoothVisibility(self.cube.reshape(-1, 6, side, side)) if use_shadows else None

    def subset(self, stride):
        return Mar7thMatFreeProxy(None, use_shadows=self.use_shadows, stride=stride, data=self._data)

    def vis(self, om, dist, sigma_deg=3.0, tau_r=0.035):
        if not self.use_shadows or self._vis is None:
            return torch.ones(om.shape[:2], dtype=om.dtype, device=om.device)
        return self._vis(om, dist, sigma_deg=sigma_deg, tau_r=tau_r)

    def nyquist_gates(self, alpha_nyq=0.20, kappa_nyq=20.0):
        a = self.alp.clamp_min(1e-4)
        bs = (a * a) / (a * a + alpha_nyq * alpha_nyq)
        k = self.kap.clamp_min(1e-4)
        bg = (kappa_nyq / (k + kappa_nyq)).square()
        af = (1.0 - 0.5 * (1.0 - bs)).clamp(0.15, 1.0)
        return bs, bg, af


def run_mar7th_native_gn(tag, pf, init_rig, disp_target, work_dir=MAR7_WORK, bounds=MAR7_BOUNDS,
                         hard_shadows=False, hi_c=HI_C * 2.5, hi_r=18.0, max_iters=18, tau=0.06, delta=0.25):
    ps = pf.subset(stride=2)
    lo = np.array(bounds[0], dtype=np.float32)
    hi = np.array(bounds[1], dtype=np.float32)
    samples = np.concatenate(pf.ids_list).astype(int).tolist()
    ch_count = len(samples) * 3
    header_bytes = 2048
    k_n = len(init_rig)

    work = Path(work_dir) / 'defect_work' / f'{tag}-{int(time.time())}'
    work.mkdir(parents=True, exist_ok=True)
    ack = work / 'eval.bin'
    status = []

    def launch():
        try:
            job = dict(mode='eval', out_dir=str(work), width=WIDTH, height=HEIGHT,
                       hard_shadows=hard_shadows, cams=MAR7_TRAIN_CAMS, samples=samples)
            run_mar7th_job(job, f'live_{tag}', work_dir=work_dir, timeout=600)
        except BaseException as e:
            status.append(e)

    lt_full, un_full = make_censored_target(disp_target, tau=tau)
    lt_flat, un_flat = lt_full.reshape(-1), un_full.reshape(-1)
    lt_sub, un_sub = lt_full[::2].reshape(-1), un_full[::2].reshape(-1)

    rig = init_rig.clone()
    rig.pos.clamp_(torch.from_numpy(lo + 1e-4), torch.from_numpy(hi - 1e-4))
    t_start = time.perf_counter()

    with staged_mar7th_bridge():
        th = threading.Thread(target=launch); th.start()
        t0 = time.monotonic()
        while not (ack.exists() and ack.stat().st_size >= header_bytes + ch_count * 4):
            if not th.is_alive() or time.monotonic() - t0 > 240:
                raise RuntimeError(f'Mar7th LiveEval startup failed: {status}')
            time.sleep(0.02)
        time.sleep(0.25)
        try:
            with ack.open('r+b') as f, mmap.mmap(f.fileno(), header_bytes + ch_count * 4) as ch:
                while ch[0] != 1:
                    if not th.is_alive(): raise RuntimeError(f'Mar7th LiveEval exited early: {status}')
                    time.sleep(0.002)

                def eval_native(r_obj):
                    kk = len(r_obj)
                    ch[8:12] = struct.pack('<i', kk); ch[12:16] = struct.pack('<i', 0)
                    rows_np = np.zeros((kk, 13), dtype='<f4')
                    rows_np[:, 0:3] = r_obj.pos.numpy(); rows_np[:, 3:6] = r_obj.rgb.numpy()
                    rows_np[:, 6] = r_obj.rng.numpy(); rows_np[:, 7:10] = r_obj.spot_dir.numpy()
                    rows_np[:, 10] = r_obj.outer_deg.numpy(); rows_np[:, 11] = (r_obj.outer_deg * r_obj.inner_ratio).numpy()
                    rows_np[:, 12] = r_obj.is_spot.float().numpy()
                    ch[32:32 + kk * 52] = rows_np.tobytes()
                    ch[0:4] = struct.pack('<i', 2)
                    while ch[0] != 1:
                        if not th.is_alive(): raise RuntimeError(f'Mar7th LiveEval exited during query: {status}')
                        time.sleep(0.001)
                    raw = np.frombuffer(ch[header_bytes:header_bytes + ch_count * 4], dtype='<f4').copy()
                    return torch.from_numpy(raw).reshape(30000, 3)

                lin0 = eval_native(rig)
                cur_loss, _, _ = huber_eval(lin0.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                init_loss = cur_loss; lin_cur = lin0; lam = 0.10; n_evals = 1; n_acc = 0

                for _it in range(max_iters):
                    _, r_sub, w_sub = huber_eval(lin_cur[::2].reshape(-1), lt_sub, un_sub, tau=tau, delta=delta)
                    sw = w_sub * (un_sub | (r_sub < 0.0)).float()
                    eps_p = 0.020 if cur_loss > 5e-4 else 0.009
                    j_mat, offsets, tangents, _ = proxy_jacobian_mixed(ps, None, rig, lin_cur[::2], fit_global=False, tau=tau, eps_p=eps_p)
                    jw = j_mat * sw[:, None]
                    h_mat = (jw.T @ j_mat).double().numpy(); g_vec = (jw.T @ r_sub).double().numpy()
                    diag_h = np.maximum(np.diag(h_mat), 1e-6); n_cols = h_mat.shape[0]

                    accepted = False
                    for _try in range(6):
                        h_damp = h_mat + lam * np.diag(diag_h) + 1e-4 * np.eye(n_cols)
                        try: step = -np.linalg.solve(h_damp, g_vec)
                        except np.linalg.LinAlgError: lam *= 5.0; continue
                        r_try = rig.clone()
                        for k in range(k_n):
                            c0, dofs = offsets[k]
                            dp = step[c0:c0+3].astype(np.float32)
                            pn = float(np.linalg.norm(dp))
                            if pn > 0.18: dp *= 0.18 / pn
                            r_try.pos[k] = torch.from_numpy(np.clip(rig.pos[k].numpy() + dp, lo + 1e-4, hi - 1e-4))
                            r_try.rgb[k] = (rig.rgb[k] * torch.from_numpy(np.exp(np.clip(step[c0+3:c0+6], -0.35, 0.35).astype(np.float32)))).clamp(LO_C, hi_c)
                            r_try.rng[k] = float(np.clip(float(rig.rng[k]) * math.exp(float(np.clip(step[c0+6], -0.25, 0.25))), 1.5, hi_r))
                            if dofs == 11:
                                t1, t2 = tangents[k]
                                d_new = rig.spot_dir[k].numpy() + float(np.clip(step[c0+7], -0.22, 0.22)) * t1 + float(np.clip(step[c0+8], -0.22, 0.22)) * t2
                                d_new /= max(float(np.linalg.norm(d_new)), 1e-8)
                                r_try.spot_dir[k] = torch.from_numpy(d_new.astype(np.float32))
                                r_try.outer_deg[k] = float(np.clip(float(rig.outer_deg[k]) * math.exp(float(np.clip(step[c0+9], -0.22, 0.22))), LO_OUT, HI_OUT))
                                r_try.inner_ratio[k] = float(np.clip(float(rig.inner_ratio[k]) + float(np.clip(step[c0+10], -0.15, 0.15)), LO_IR, HI_IR))

                        lin_t = eval_native(r_try); n_evals += 1
                        l_t, _, _ = huber_eval(lin_t.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                        if l_t < cur_loss - 1e-7:
                            rig, lin_cur, cur_loss = r_try, lin_t, l_t
                            lam = max(lam * 0.45, 5e-3); n_acc += 1; accepted = True; break
                        lam = min(lam * 4.0, 1e4)
                    if not accepted: break
                ch[:4] = struct.pack('<i', 3)
        finally:
            th.join()
        if status: raise status[0]

    return rig, dict(init_nat_loss=init_loss, final_nat_loss=cur_loss, nat_evals=n_evals,
                     accepted=n_acc, defect_s=time.perf_counter() - t_start)


def main(work_dir=MAR7_WORK):
    work_dir = Path(work_dir)
    benchmarks = json.loads((work_dir / 'mar7th_benchmarks.json').read_text(encoding='utf-8'))
    pool_xyz = np.load(work_dir / 'geom' / 'pool_256.npy')
    proxy_pt = work_dir / 'matfree-mar7th-crp.pt'
    results = {}

    for bname, cfg in benchmarks.items():
        h_sh, use_auth, gt_lights = bool(cfg['hard_shadows']), bool(cfg['use_authored']), cfg['lights']
        pf = Mar7thMatFreeProxy(proxy_pt, use_shadows=h_sh)
        ps = pf.subset(stride=5); bs1, bg1, _ = ps.nyquist_gates()

        if use_auth:
            shell = []
            for gx in np.linspace(-3.2, 3.2, 4):
                for gz in np.linspace(-3.5, 3.5, 4):
                    shell.append([gx, 4.1, gz])
            for gx in np.linspace(-2.5, 2.5, 3):
                for gy in (1.2, 2.5):
                    shell.append([gx, gy, -7.2]); shell.append([gx, gy, 7.5])
            pool_use = np.vstack([pool_xyz, np.asarray(shell, dtype=np.float32)])
            use_bounds = ((-4.8, 0.35, -8.5), (4.8, 4.8, 8.8))
            hi_c_use, hi_r_use = 36.0, 36.0
        else:
            pool_use, use_bounds, hi_c_use, hi_r_use = pool_xyz, MAR7_BOUNDS, HI_C, HI_R

        d_s1 = build_mixed_dictionary(ps, pool_use, range_ref=10.0 if use_auth else 7.0, sigma_deg=4.5, tau_r=0.08,
                                      beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=0.12)
        d_full = build_mixed_dictionary(ps, pool_use, range_ref=10.0 if use_auth else 7.0, sigma_deg=4.0, tau_r=0.06)

        y_full = np.fromfile(work_dir / 'gt' / bname / 'disp3.rgb', '<f4').reshape(3, N_PIX, 3)
        y_disp = np.concatenate([y_full[i, pf.ids_list[i]] for i in range(3)], axis=0)

        rig_proxy, pinfo = solve_mixed_proxy(
            pf, ps, pf.dark, None, pool_use, d_s1, d_full, y_disp, use_bounds,
            fit_global=False, k_max=16 if use_auth else 14,
            eps0=1.0e-4 if not use_auth else 1.8e-4,
            beta_pt=0.060 if not use_auth else 0.042, beta_sp=0.070 if not use_auth else 0.052,
            hi_c=hi_c_use, hi_r=hi_r_use,
        )
        rig_final, ginfo = run_mar7th_native_gn(
            bname, pf, rig_proxy, y_disp, work_dir=work_dir, bounds=use_bounds,
            hard_shadows=h_sh, hi_c=hi_c_use * 1.5, hi_r=hi_r_use * 1.5,
        )

        est_dir = work_dir / 'est' / bname; est_dir.mkdir(parents=True, exist_ok=True)
        with staged_mar7th_bridge():
            run_mar7th_job(dict(mode='render', out_dir=str(est_dir), width=WIDTH, height=HEIGHT,
                                use_authored=False, hard_shadows=h_sh, cams=MAR7_CAMS,
                                rig=[make_mar7_spec(l) for l in rig_final.to_list()]), f'est_{bname}', work_dir)

        f_est = np.fromfile(est_dir / 'full.rgb', '<f4').reshape(5, N_PIX, 3)
        f_gt = np.fromfile(work_dir / 'gt' / bname / 'full.rgb', '<f4').reshape(5, N_PIX, 3)
        psnrs = [float(-10.0 * math.log10(max(float(np.mean((display(torch.from_numpy(f_est[vi].copy())).numpy() - display(torch.from_numpy(f_gt[vi].copy())).numpy()) ** 2)), 1e-10))) for vi in range(5)]
        rec = dict(hard_shadows=h_sh, use_authored=use_auth,
                   V0_raw=raw_rel(f_est[0], f_gt[0]), V3_raw=raw_rel(f_est[3], f_gt[3]), V4_raw=raw_rel(f_est[4], f_gt[4]),
                   PSNR_V0=psnrs[0], PSNR_V1=psnrs[1], PSNR_V2=psnrs[2], PSNR_V3=psnrs[3], PSNR_V4=psnrs[4],
                   lights=rig_final.to_list(), **pinfo, **ginfo)
        if gt_lights is not None:
            est_list = rig_final.to_list()
            dm = np.linalg.norm(np.asarray([l['pos'] for l in est_list])[:, None] - np.asarray([l['pos'] for l in gt_lights])[None, :], axis=-1)
            ri, ci = linear_sum_assignment(dm); ds = dm[ri, ci]
            type_ok = sum(1 for a, b in zip(ri, ci) if bool(est_list[a]['is_spot']) == bool(gt_lights[b]['is_spot']))
            cos_rgb, rgb_rel, dir_errs, out_errs = [], [], [], []
            for a, b in zip(ri, ci):
                le, lg = est_list[a], gt_lights[b]
                u, v = np.asarray(le['rgb']), np.asarray(lg['rgb'])
                cos_rgb.append(float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-8)))
                rgb_rel.append(float(np.linalg.norm(u - v) / max(np.linalg.norm(v), 1e-8)))
                if lg['is_spot'] and le['is_spot']:
                    de, dg = np.asarray(le['dir']), np.asarray(lg['dir'])
                    dir_errs.append(math.degrees(math.acos(float(np.clip(np.dot(de, dg) / max(np.linalg.norm(de) * np.linalg.norm(dg), 1e-8), -1.0, 1.0)))))
                    out_errs.append(abs(le['outer'] - lg['outer']))
            rec.update(dict(k_gt=len(gt_lights), type_acc=f'{type_ok}/{len(ri)}', d_med=float(np.median(ds)),
                            d_mean=float(ds.mean()), d_max=float(ds.max()), n_5cm=int((ds <= 0.05).sum()),
                            n_10cm=int((ds <= 0.10).sum()), rgb_cosine=float(np.mean(cos_rgb)), rgb_rel_err=float(np.mean(rgb_rel)),
                            spot_dir_err_deg=float(np.mean(dir_errs)) if dir_errs else None,
                            spot_outer_err_deg=float(np.mean(out_errs)) if out_errs else None))
        results[bname] = rec
    (work_dir / 'mar7th_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
