"""E42-O Unified Coarse-to-Fine Global-to-Local Proxy Solver.

Unifies:
  1. Display-only Censored Log-HDR Inversion + Strictly-Convex C^2 Asymmetric Pseudo-Huber Loss.
  2. 4-Axis Physical Continuation:
       - Support: 256-point global convex sparse deconvolution -> continuous coalescence -> ADCG Relocate/Split
       - Specular/SG frequency: Nyquist gating beta -> 1.0
       - Stylized ramp edge sharpness: tau_ramp_floor 0.12 -> 0.0
       - Visibility sharpness: 6 deg / 0.15m -> 3 deg / 0.035m
  3. Exact Second-Order Dipole Split Certificate (ADCG measure-space dual of Merge) alongside
     Frank-Wolfe Global Relocate.
"""
import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from e38_autolight_proxy import attenuation, basis, display, unit
from e40_base import ROOT, W as W40
from e42_proxy import (
    HI_I, LO_I, N_PIX, PROFILES_BOUNDS, VIEWS, W39,
    MultiViewMatFreeProxy, fit_per_pixel_matfree, stylized_point_response_exact,
)

SCENES = ['inside', 'museum', 'alchemist']
CLASSES = ['spread', 'overlap', 'weak', 'occluded']
DEFAULT_WORK = ROOT / 'tmp/e42-o'


def inv_srgb(y):
    return np.where(y <= 0.04045, y / 12.92, ((np.clip(y, 0.04045, 1.0) + 0.055) / 1.055) ** 2.4)


def make_censored_target(y_disp, tau=0.1, sat_thresh=0.992):
    """Analytically invert display sRGB(1 - exp(-x)) on unsaturated pixels; one-sided lower bound on saturated."""
    y_np = np.asarray(y_disp, dtype=np.float32)
    unsat = y_np < sat_thresh
    y_lin_srgb = inv_srgb(np.minimum(y_np, sat_thresh))
    hdr_est = -np.log(np.clip(1.0 - y_lin_srgb, 1e-6, 1.0))
    log_tgt = torch.from_numpy(np.log1p(np.maximum(hdr_est, 0.0) / tau).astype(np.float32))
    return log_tgt, torch.from_numpy(unsat)


def read_pool(scene_name):
    with (W40 / 'pool' / scene_name / 'stream.csv').open() as f:
        r = list(csv.DictReader(f))
    return np.asarray([[float(l[k]) for k in 'xyz'] for l in r], dtype=np.float32)


def rig_to_arr(rig):
    lights = rig['lights'] if isinstance(rig, dict) and 'lights' in rig else rig
    return np.asarray([[float(l['p']['x']), float(l['p']['y']), float(l['p']['z']), float(l['intensity'])] for l in lights], dtype=np.float32)


def arr_to_rig(arr):
    return [{'p': {'x': float(r[0]), 'y': float(r[1]), 'z': float(r[2])}, 'intensity': float(r[3])} for r in arr]


def hungarian_dist(a_xyz, b_xyz):
    d = np.linalg.norm(a_xyz[:, None, :] - b_xyz[None, :, :], axis=-1)
    r, c = linear_sum_assignment(d)
    ds = d[r, c]
    return float(ds.max()), float(ds.mean()), ds


def asym_huber_censored_log_loss(pred_lin, log_tgt, unsat, tau=0.1, delta_pos=0.25, delta_neg=None):
    """Strictly-convex C^2-at-0 Asymmetric Pseudo-Huber censored log-HDR loss."""
    log_p = torch.log1p(pred_lin.clamp_min(0.0) / tau)
    r = log_p - log_tgt
    r_eff = torch.where(unsat, r, r.clamp_max(0.0))
    if delta_neg is None:
        d = delta_pos
    else:
        d = torch.where(r_eff >= 0.0, torch.as_tensor(delta_pos, dtype=r.dtype), delta_neg)
    d2 = d * d
    return (d2 * (torch.sqrt(1.0 + (r_eff / d).square()) - 1.0)).mean()


@torch.no_grad()
def solve_projected_bb_asym_huber(c_mat, d_vec, log_tgt_flat, unsat_flat, l1_vec, w_init,
                                  iters=100, tau=0.1, delta_pos=0.25, delta_neg_flat=None, w_max=HI_I):
    """Strictly-convex Projected Barzilai-Borwein under Asymmetric Pseudo-Huber censored log-HDR loss."""
    w = w_init.clone().clamp(0.0, w_max)
    m3 = float(d_vec.numel())
    d_pos_t = torch.tensor(delta_pos, dtype=torch.float32)
    if delta_neg_flat is None:
        delta_neg_flat = d_pos_t

    def obj_grad(wv):
        pred = d_vec + wv @ c_mat
        denom = pred.clamp_min(0.0) + tau
        r = torch.log1p(pred.clamp_min(0.0) / tau) - log_tgt_flat
        r_eff = torch.where(unsat_flat, r, r.clamp_max(0.0))
        d = torch.where(r_eff >= 0.0, d_pos_t, delta_neg_flat)
        inv_s = torch.rsqrt(1.0 + (r_eff / d).square())
        loss = float((d * d * (1.0 / inv_s - 1.0)).mean() + (l1_vec * wv).sum())
        dloss_dr = (r_eff * inv_s) / m3
        dloss_dpred = torch.where(unsat_flat | (r < 0.0), dloss_dr / denom, torch.zeros_like(r))
        grad = c_mat @ dloss_dpred + l1_vec
        return loss, grad

    f, g = obj_grad(w)
    step = 0.5 / max(float(g.norm()), 1e-4)
    for _ in range(iters):
        w_new = (w - step * g).clamp(0.0, w_max)
        dw = w_new - w
        if float(dw.abs().max()) < 1e-7:
            break
        f_new, g_new = obj_grad(w_new)
        s = step
        bt = 0
        while f_new > f + 1e-4 * float((g * dw).sum()) and bt < 6:
            s *= 0.4
            w_new = (w - s * g).clamp(0.0, w_max)
            dw = w_new - w
            f_new, g_new = obj_grad(w_new)
            bt += 1
        dg = g_new - g
        denom_bb = float((dw * dg).sum())
        if denom_bb > 1e-12:
            step = min(max(float((dw * dw).sum()) / denom_bb, 1e-4), 50.0)
        else:
            step = max(s * 1.2, 1e-3)
        w, f, g = w_new, f_new, g_new
    return w, f


@torch.no_grad()
def fw_oracle_pick_asym(base_lin, c_pool, col_norm, pool_xyz, log_tgt, unsat, existing_pos=None,
                        tau=0.1, delta_pos=0.25, delta_neg=None, top_m=10, min_sep=0.20):
    """Frank-Wolfe negative-gradient screening + exact 1D intensity line search over top pool atoms."""
    m3 = float(base_lin.numel())
    pred_f = base_lin.reshape(-1)
    lt_f = log_tgt.reshape(-1)
    un_f = unsat.reshape(-1)
    r = torch.log1p(pred_f.clamp_min(0.0) / tau) - lt_f
    r_eff = torch.where(un_f, r, r.clamp_max(0.0))
    d = delta_pos if delta_neg is None else torch.where(r_eff >= 0.0, torch.as_tensor(delta_pos, dtype=r.dtype), delta_neg.reshape(-1))
    dloss_dr = (r_eff * torch.rsqrt(1.0 + (r_eff / d).square())) / m3
    dloss_dp = torch.where(un_f | (r < 0.0), dloss_dr / (pred_f.clamp_min(0.0) + tau), torch.zeros_like(r))

    scores = -(c_pool @ dloss_dp) / col_norm.clamp_min(1e-4)
    if existing_pos is not None and len(existing_pos) > 0:
        pts_t = torch.as_tensor(pool_xyz, dtype=torch.float32)
        dmin = torch.cdist(pts_t, existing_pos).min(dim=1).values
        scores = torch.where(dmin < min_sep, torch.full_like(scores, -1e9), scores)

    top_idx = torch.topk(scores, min(top_m, len(scores))).indices.tolist()
    best_loss = float('inf')
    best_idx = top_idx[0]
    best_w = 0.5
    grid = [0.08, 0.20, 0.45, 0.90, 1.60, 2.80, 4.50]
    dn_f = delta_neg.reshape(-1) if delta_neg is not None else None
    for idx in top_idx:
        col = c_pool[idx]
        for w_try in grid:
            l_try = float(asym_huber_censored_log_loss(pred_f + w_try * col, lt_f, un_f, tau=tau,
                                                       delta_pos=delta_pos, delta_neg=dn_f))
            if l_try < best_loss:
                best_loss = l_try
                best_idx = idx
                best_w = w_try
    return torch.as_tensor(pool_xyz[best_idx], dtype=torch.float32), float(best_w), best_loss


@torch.no_grad()
def render_pool_matfree(proxy, pool_xyz, chunk=32, sigma_deg=4.5, tau_r=0.08,
                        beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
    p_len = len(pool_xyz)
    pts = torch.as_tensor(pool_xyz, dtype=torch.float32)
    ones = torch.ones((p_len,), dtype=torch.float32)
    out = []
    for i in range(0, p_len, chunk):
        c = proxy.lamp_contributions(
            pts[i:i+chunk], ones[i:i+chunk], sigma_deg=sigma_deg, tau_r=tau_r,
            beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
        )
        out.append(c.permute(1, 0, 2).reshape(-1, len(proxy.x) * 3))
    return torch.cat(out, dim=0)


def slide_matfree(proxy, log_tgt, unsat, pos_init, pow_init, bounds, steps=35,
                  sigma_deg=5.0, tau_r=0.10, beta_spec=None, beta_sg=None, tau_ramp_floor=0.0,
                  tau=0.08, delta_pos=0.25, delta_neg=None, lr_pos=0.08, lr_logp=0.10):
    lo, hi = torch.tensor(bounds[0], dtype=torch.float32), torch.tensor(bounds[1], dtype=torch.float32)
    pos = pos_init.detach().clone().clamp(lo, hi).requires_grad_(True)
    log_p = pow_init.detach().clone().clamp(LO_I, HI_I).log().requires_grad_(True)

    opt = torch.optim.Adam([
        {'params': [pos], 'lr': lr_pos},
        {'params': [log_p], 'lr': lr_logp},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_pos * 0.08)

    best_loss = float('inf')
    best_pos = pos.detach().clone()
    best_pow = log_p.detach().exp().clone()
    for _ in range(steps):
        opt.zero_grad()
        pw = log_p.exp()
        pred = proxy.linear(pos, pw, sigma_deg=sigma_deg, tau_r=tau_r,
                            beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor)
        loss = asym_huber_censored_log_loss(pred, log_tgt, unsat, tau=tau, delta_pos=delta_pos, delta_neg=delta_neg)
        val = float(loss.detach())
        if val < best_loss:
            best_loss = val
            best_pos = pos.detach().clone()
            best_pow = pw.detach().clone()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([pos, log_p], max_norm=2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            pos.clamp_(lo, hi)
            log_p.clamp_(math.log(LO_I), math.log(HI_I))
    with torch.no_grad():
        val = float(asym_huber_censored_log_loss(
            proxy.linear(pos, log_p.exp(), sigma_deg=sigma_deg, tau_r=tau_r,
                         beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor),
            log_tgt, unsat, tau=tau, delta_pos=delta_pos, delta_neg=delta_neg))
        if val < best_loss:
            best_loss = val
            best_pos = pos.detach().clone()
            best_pow = log_p.detach().exp().clone()
    return best_pos, best_pow, best_loss


@torch.no_grad()
def propose_dipole_split(proxy_sub, pos, pw, slot, bounds, log_tgt, unsat,
                         sigma_deg=4.0, tau_r=0.06, tau=0.06, delta_pos=0.25, eps_probe=0.10, split_sep=0.18):
    """Exact Second-Order Dipole Split Certificate (ADCG measure-space dual of Coalescence/Merge)."""
    k_lamps = len(pos)
    lo, hi = torch.tensor(bounds[0], dtype=torch.float32), torch.tensor(bounds[1], dtype=torch.float32)
    other = [j for j in range(k_lamps) if j != slot]

    contrib = proxy_sub.lamp_contributions(pos, pw, sigma_deg=sigma_deg, tau_r=tau_r)
    base_lin = proxy_sub.dark + contrib[:, other].sum(dim=1)
    m3 = float(base_lin.numel())
    r = torch.log1p(base_lin.clamp_min(0.0) / tau) - log_tgt
    r_eff = torch.where(unsat, r, r.clamp_max(0.0))
    dloss_dr = (r_eff * torch.rsqrt(1.0 + (r_eff / delta_pos).square())) / m3
    g_lin = torch.where(unsat | (r < 0.0), dloss_dr / (base_lin.clamp_min(0.0) + tau), torch.zeros_like(r))

    axes = torch.tensor([
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [0.7071, 0.7071, 0.0], [0.7071, -0.7071, 0.0],
        [0.7071, 0.0, 0.7071], [0.7071, 0.0, -0.7071],
        [0.0, 0.7071, 0.7071], [0.0, 0.7071, -0.7071],
    ], dtype=torch.float32)

    probe_pos, probe_pw, meta = [], [], []
    for m in other:
        pm = pos[m]
        wm = float(pw[m])
        if wm < 0.20:
            continue
        for ax in axes:
            probe_pos.append((pm + eps_probe * ax).clamp(lo + 1e-3, hi - 1e-3))
            probe_pos.append((pm - eps_probe * ax).clamp(lo + 1e-3, hi - 1e-3))
            probe_pw.append(wm)
            probe_pw.append(wm)
            meta.append((m, ax))

    if not meta:
        return []

    p_pos_t = torch.stack(probe_pos, dim=0)
    p_pw_t = torch.tensor(probe_pw, dtype=torch.float32)
    p_contribs = [proxy_sub.lamp_contributions(p_pos_t[i0:i0+36], p_pw_t[i0:i0+36], sigma_deg=sigma_deg, tau_r=tau_r)
                  for i0 in range(0, len(p_pos_t), 36)]
    p_contrib = torch.cat(p_contribs, dim=1)

    best_per_m = {}
    for idx_c, (m, ax) in enumerate(meta):
        d2_c = 0.5 * (p_contrib[:, 2 * idx_c] + p_contrib[:, 2 * idx_c + 1]) - contrib[:, m]
        sc = float((g_lin * d2_c).sum())
        if m not in best_per_m or sc < best_per_m[m][0]:
            best_per_m[m] = (sc, ax)

    ranked = sorted(best_per_m.items(), key=lambda kv: kv[1][0])
    proposals = []
    for m, (sc, ax) in ranked[:2]:
        pm = pos[m]
        w_half = max(float(pw[m]) * 0.5, LO_I)
        p1 = (pm + split_sep * ax).clamp(lo + 1e-3, hi - 1e-3)
        p2 = (pm - split_sep * ax).clamp(lo + 1e-3, hi - 1e-3)
        if float(torch.norm(p1 - p2)) < 0.08:
            continue
        keep = [j for j in range(k_lamps) if j not in (slot, m)]
        c_pos = torch.cat([pos[keep], p1[None], p2[None]], dim=0)
        c_pw = torch.cat([pw[keep], torch.tensor([w_half, w_half], dtype=torch.float32)], dim=0)
        proposals.append((sc, c_pos, c_pw))
    return proposals


def solve_ab_unified(proxy_full, proxy_sub, pool_xyz, c_pool_s1, c_pool_full, y_disp_full, bounds,
                     k_lamps=7, tau_s1=0.10, tau_s2=0.06, tau_s3=0.06, delta_pos=0.25):
    """Unified 3-Stage Material-Free Proxy Solver."""
    t0 = time.perf_counter()

    lt1_full, un1_full = make_censored_target(y_disp_full, tau=tau_s1)
    lt2_full, un2_full = make_censored_target(y_disp_full, tau=tau_s2)
    lt3_full, un3_full = make_censored_target(y_disp_full, tau=tau_s3)

    lt1_sub, un1_sub = lt1_full[::5], un1_full[::5]
    lt2_sub, un2_sub = lt2_full[::5], un2_full[::5]

    beta_spec_s1, beta_sg_s1, active_frac_s1 = proxy_sub.nyquist_gates(alpha_nyq=0.20, kappa_nyq=20.0)
    dneg_s1 = (0.03 + (delta_pos - 0.03) * active_frac_s1)[:, None].expand(-1, 3)
    dneg_s1_flat = dneg_s1.reshape(-1)
    tr_floor_s1 = 0.12

    d_sub = proxy_sub.dark.reshape(-1)
    lt1_flat, un1_flat = lt1_sub.reshape(-1), un1_sub.reshape(-1)
    col_norm_s1 = torch.log1p(c_pool_s1.clamp_min(0.0) / tau_s1).norm(dim=1).clamp_min(1e-4)
    col_scale_s1 = col_norm_s1 / math.sqrt(d_sub.numel())
    col_norm_s1_t2 = torch.log1p(c_pool_s1.clamp_min(0.0) / tau_s2).norm(dim=1).clamp_min(1e-4)
    col_norm_full_t2 = torch.log1p(c_pool_full.clamp_min(0.0) / tau_s2).norm(dim=1).clamp_min(1e-4)

    # Stage 1: Global Convex Sparse Deconvolution -> Continuous Coalescence -> Smooth FW Exchange
    w0 = torch.full((len(pool_xyz),), 0.02, dtype=torch.float32)
    w0, _ = solve_projected_bb_asym_huber(c_pool_s1, d_sub, lt1_flat, un1_flat, 1e-6 * col_scale_s1, w0,
                                          iters=120, tau=tau_s1, delta_pos=delta_pos, delta_neg_flat=dneg_s1_flat)
    w = w0.clone()
    for _ in range(2):
        eff = w * col_scale_s1
        l1_vec = 8.0e-5 * col_scale_s1 / (eff + 0.005)
        w, _ = solve_projected_bb_asym_huber(c_pool_s1, d_sub, lt1_flat, un1_flat, l1_vec, w,
                                             iters=80, tau=tau_s1, delta_pos=delta_pos, delta_neg_flat=dneg_s1_flat)

    eff = (w * col_scale_s1).numpy()
    w_np = w.numpy()
    active = np.flatnonzero((w_np > 0.010) & (eff > 0.0006))
    if len(active) > 16:
        active = active[np.argsort(-eff[active])[:16]]
    if len(active) < 12:
        eff0 = (w0 * col_scale_s1).numpy()
        used = set(active.tolist())
        extra = [int(i) for i in np.argsort(-eff0) if int(i) not in used and w0[i] > 0.004][:12 - len(active)]
        active = np.array(active.tolist() + extra, dtype=np.int64)
        w_use = np.maximum(w_np[active], w0.numpy()[active])
    else:
        w_use = w_np[active]

    pos = torch.as_tensor(pool_xyz[active], dtype=torch.float32)
    pw = torch.as_tensor(np.clip(w_use, LO_I, HI_I), dtype=torch.float32)
    n_seed = len(active)

    if len(pos) > k_lamps:
        pos, pw, _ = slide_matfree(proxy_sub, lt1_sub, un1_sub, pos, pw, bounds,
                                   steps=35, sigma_deg=6.0, tau_r=0.15,
                                   beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1,
                                   tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, lr_pos=0.08, lr_logp=0.12)

    while len(pos) > k_lamps:
        m_cur = len(pos)
        with torch.no_grad():
            contrib = proxy_sub.lamp_contributions(pos, pw, sigma_deg=5.0, tau_r=0.10,
                                                   beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1)
            tot_lin = proxy_sub.dark + contrib.sum(dim=1)
            dist_mat = torch.cdist(pos, pos) + torch.eye(m_cur) * 1e6
            if float(dist_mat.min()) < 0.10:
                flat_i = int(dist_mat.argmin())
                i, j = flat_i // m_cur, flat_i % m_cur
                wi, wj = float(pw[i]), float(pw[j])
                wsum = min(wi + wj, HI_I)
                p_new = (wi * pos[i] + wj * pos[j]) / max(wi + wj, 1e-6)
                keep = [k for k in range(m_cur) if k not in (i, j)]
                pos = torch.cat([pos[keep], p_new[None]], dim=0)
                pw = torch.cat([pw[keep], torch.tensor([wsum], dtype=torch.float32)], dim=0)
                continue

            best_loss = float('inf')
            best_pos, best_pw = None, None
            for i in range(m_cur):
                l_try = float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt1_sub, un1_sub,
                                                           tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                if l_try < best_loss:
                    keep = [k for k in range(m_cur) if k != i]
                    best_loss, best_pos, best_pw = l_try, pos[keep], pw[keep]
            pairs = [(i, j) for i in range(m_cur) for j in range(i + 1, m_cur) if float(dist_mat[i, j]) < 1.5]
            if pairs:
                m_pos = torch.stack([(pw[i] * pos[i] + pw[j] * pos[j]) / (pw[i] + pw[j]).clamp_min(1e-6) for i, j in pairs])
                m_pw = torch.stack([(pw[i] + pw[j]).clamp(LO_I, HI_I) for i, j in pairs])
                m_contrib = proxy_sub.lamp_contributions(m_pos, m_pw, sigma_deg=5.0, tau_r=0.10,
                                                         beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1)
                for pi, (i, j) in enumerate(pairs):
                    lin_try = tot_lin - contrib[:, i] - contrib[:, j] + m_contrib[:, pi]
                    l_try = float(asym_huber_censored_log_loss(lin_try, lt1_sub, un1_sub,
                                                               tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                    if l_try < best_loss:
                        keep = [k for k in range(m_cur) if k not in (i, j)]
                        best_loss = l_try
                        best_pos = torch.cat([pos[keep], m_pos[pi:pi+1]], dim=0)
                        best_pw = torch.cat([pw[keep], m_pw[pi:pi+1]], dim=0)
            pos, pw = best_pos, best_pw
        if len(pos) > k_lamps:
            pos, pw, _ = slide_matfree(proxy_sub, lt1_sub, un1_sub, pos, pw, bounds,
                                       steps=12, sigma_deg=5.0, tau_r=0.10,
                                       beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1,
                                       tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, lr_pos=0.05, lr_logp=0.08)

    pos, pw, cur_s1 = slide_matfree(proxy_sub, lt1_sub, un1_sub, pos, pw, bounds,
                                    steps=40, sigma_deg=4.5, tau_r=0.08,
                                    beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1,
                                    tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, lr_pos=0.07, lr_logp=0.10)

    n_reloc, n_split = 0, 0
    for _sweep in range(2):
        with torch.no_grad():
            contrib = proxy_sub.lamp_contributions(pos, pw, sigma_deg=4.5, tau_r=0.08,
                                                   beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1)
            tot_lin = proxy_sub.dark + contrib.sum(dim=1)
            cur_s1 = float(asym_huber_censored_log_loss(tot_lin, lt1_sub, un1_sub, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
            loo = [float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt1_sub, un1_sub, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                   for i in range(k_lamps)]
        any_imp = False
        for slot in np.argsort(loo)[:3]:
            slot = int(slot)
            keep = [j for j in range(k_lamps) if j != slot]
            with torch.no_grad():
                base_m = proxy_sub.linear(pos[keep], pw[keep], sigma_deg=4.5, tau_r=0.08,
                                          beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1)
                p_new, i_new, _ = fw_oracle_pick_asym(base_m, c_pool_s1, col_norm_s1, pool_xyz, lt1_sub, un1_sub,
                                                      existing_pos=pos[keep], tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, top_m=10)
            if float(torch.norm(p_new - pos[slot])) < 0.25:
                continue
            cand_pos = torch.cat([pos[keep], p_new[None]], dim=0)
            cand_pw = torch.cat([pw[keep], torch.tensor([i_new], dtype=torch.float32)], dim=0)
            cand_pos, cand_pw, cand_l = slide_matfree(proxy_sub, lt1_sub, un1_sub, cand_pos, cand_pw, bounds,
                                                      steps=35, sigma_deg=4.5, tau_r=0.08,
                                                      beta_spec=beta_spec_s1, beta_sg=beta_sg_s1, tau_ramp_floor=tr_floor_s1,
                                                      tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, lr_pos=0.065, lr_logp=0.09)
            if cand_l < cur_s1 * 0.985:
                pos, pw, cur_s1 = cand_pos, cand_pw, cand_l
                n_reloc += 1
                any_imp = True
                break
        if not any_imp:
            break

    # Stage 2: Full Exact Material-Free BRDF + Unified ADCG Relocate & Second-Order Dipole Split
    pos, pw, cur_s2 = slide_matfree(proxy_sub, lt2_sub, un2_sub, pos, pw, bounds,
                                    steps=40, sigma_deg=4.0, tau_r=0.06,
                                    tau=tau_s2, delta_pos=delta_pos, lr_pos=0.055, lr_logp=0.08)

    for _sweep in range(3):
        with torch.no_grad():
            contrib = proxy_sub.lamp_contributions(pos, pw, sigma_deg=4.0, tau_r=0.06)
            tot_lin = proxy_sub.dark + contrib.sum(dim=1)
            cur_s2 = float(asym_huber_censored_log_loss(tot_lin, lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos))
            loo = [float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos))
                   for i in range(k_lamps)]

        best_move = None
        for slot in np.argsort(loo)[:3]:
            slot = int(slot)
            keep = [j for j in range(k_lamps) if j != slot]

            with torch.no_grad():
                base_m = proxy_sub.linear(pos[keep], pw[keep], sigma_deg=4.0, tau_r=0.06)
                p1, i1, l1 = fw_oracle_pick_asym(base_m, c_pool_s1, col_norm_s1_t2, pool_xyz, lt2_sub, un2_sub,
                                                 existing_pos=pos[keep], tau=tau_s2, delta_pos=delta_pos, top_m=10)
                p2, i2, l2 = fw_oracle_pick_asym(base_m, c_pool_full, col_norm_full_t2, pool_xyz, lt2_sub, un2_sub,
                                                 existing_pos=pos[keep], tau=tau_s2, delta_pos=delta_pos, top_m=10)
                p_new, i_new = (p1, i1) if l1 <= l2 else (p2, i2)
            if float(torch.norm(p_new - pos[slot])) >= 0.25:
                r_pos = torch.cat([pos[keep], p_new[None]], dim=0)
                r_pw = torch.cat([pw[keep], torch.tensor([i_new], dtype=torch.float32)], dim=0)
                r_pos, r_pw, r_l = slide_matfree(proxy_sub, lt2_sub, un2_sub, r_pos, r_pw, bounds,
                                                 steps=38, sigma_deg=4.0, tau_r=0.06,
                                                 tau=tau_s2, delta_pos=delta_pos, lr_pos=0.055, lr_logp=0.08)
                if r_l < cur_s2 * 0.992 and (best_move is None or r_l < best_move[0]):
                    best_move = (r_l, r_pos, r_pw, 'reloc')

            split_props = propose_dipole_split(proxy_sub, pos, pw, slot, bounds, lt2_sub, un2_sub,
                                               sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos)
            for _sc, s_pos0, s_pw0 in split_props:
                s_pos, s_pw, s_l = slide_matfree(proxy_sub, lt2_sub, un2_sub, s_pos0, s_pw0, bounds,
                                                 steps=38, sigma_deg=4.0, tau_r=0.06,
                                                 tau=tau_s2, delta_pos=delta_pos, lr_pos=0.055, lr_logp=0.08)
                if s_l < cur_s2 * 0.992 and (best_move is None or s_l < best_move[0]):
                    best_move = (s_l, s_pos, s_pw, 'split')

            if best_move is not None and best_move[0] < cur_s2 * 0.96:
                break

        if best_move is not None:
            cur_s2, pos, pw, kind = best_move
            if kind == 'reloc':
                n_reloc += 1
            else:
                n_split += 1
        else:
            break

    # Stage 3: Full Exact Material-Free BRDF + Sharp Shadows (3 deg / 0.035m) on 15,000 Pixels
    proxy_mid = proxy_full.subset(stride=2)
    pos, pw, fin_loss = slide_matfree(proxy_mid, lt3_full[::2], un3_full[::2], pos, pw, bounds,
                                      steps=60, sigma_deg=3.0, tau_r=0.035,
                                      tau=tau_s3, delta_pos=delta_pos, lr_pos=0.025, lr_logp=0.035)

    out = np.column_stack([pos.numpy(), pw.numpy()]).astype(np.float32)
    return out, dict(n_seed=n_seed, n_reloc=n_reloc, n_split=n_split, loss=fin_loss, seconds=time.perf_counter() - t0)


def run_all_24(cache_dir=None, out_path=None):
    cache_dir = Path(cache_dir) if cache_dir else (DEFAULT_WORK / 'proxy_cache')
    out_path = Path(out_path) if out_path else (DEFAULT_WORK / 'e42_proxy_solutions.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rigs = json.loads((W40 / 'evaluation/rigs.json').read_text())
    out_rigs = {}
    proxies = {}
    for mat in ['A', 'C']:
        for s in SCENES:
            if (s, mat) not in proxies:
                pf = MultiViewMatFreeProxy(s, mat, cache_dir=cache_dir)
                ps = pf.subset(stride=5)
                pool_xyz = read_pool(s)
                bs1, bg1, _ = ps.nyquist_gates()
                c_s1 = render_pool_matfree(ps, pool_xyz, sigma_deg=4.5, tau_r=0.08, beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=0.12)
                c_full = render_pool_matfree(ps, pool_xyz, sigma_deg=4.0, tau_r=0.06)
                proxies[(s, mat)] = (pf, ps, pool_xyz, c_s1, c_full)
            pf, ps, pool_xyz, c_s1, c_full = proxies[(s, mat)]
            for c in CLASSES:
                key = f'{s}-{c}'
                y_full = np.fromfile(W40 / f'online/p0/targets/{key}-{mat}-3.rgb', '<f4').reshape(3, N_PIX, 3)
                y_disp = np.concatenate([y_full[i, pf.ids_list[i]] for i in range(3)], axis=0)
                est, info = solve_ab_unified(pf, ps, pool_xyz, c_s1, c_full, y_disp, PROFILES_BOUNDS[s], k_lamps=7)
                gt_arr = rig_to_arr(rigs[key]['rig'])
                d_max, d_mean, _ = hungarian_dist(est[:, :3], gt_arr[:, :3])
                out_rigs[f'{key}-{mat}'] = dict(rig=arr_to_rig(est), d_max=d_max, d_mean=d_mean, **info)
                print(f'  {key:18s}-{mat} | d_max={d_max:.3f}m (d_mean={d_mean:.3f}m) | rel={info["n_reloc"]} spl={info["n_split"]} | {info["seconds"]:.1f}s', flush=True)
    out_path.write_text(json.dumps(out_rigs, indent=2))
    return out_path


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd == 'all':
        run_all_24()
