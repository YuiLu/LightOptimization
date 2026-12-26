"""E43-O Realistic Multi-Color + Variable-Range + Unknown-K Material-Free Solver & Native Unity Defect-GN.

Solves realistic scenes (Alchemist House medieval RGB, March 7th's Room multi-color glossy palette,
and real Unity Forward+ StylizedPointResponse.shader hard-band Toon+Rim) without knowing light count K:
  - Per-lamp 7 DoF: (x, y, z, R, G, B, range)
  - Stage 1: Strictly-Convex Group-Sparse RGB Global Deconvolution (ell_{2,1} IRLS) -> MDL-Guided Coalescence
  - Stage 2: Full Material-Free BRDF + Unified Unknown-K ADCG Moves (Birth, Dipole Split, Prune, Relocate)
  - Stage 3: High-res sharp-shadow continuous polish (15,000 pts)
  - Stage 4: Live Native Unity Defect-GN (E43RgbEval: 7K-col Material-Free Proxy Jacobian + Native URP/Stylized Residual)
"""
import json
import math
import mmap
import os
import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch

ROOT_MVP = Path(__file__).resolve().parent
if str(ROOT_MVP) not in sys.path:
    sys.path.insert(0, str(ROOT_MVP))

from e38_autolight_proxy import display
from e39_metrics import frame
from e40_base import H, ROOT, T
from e40_solve import P, host, staged
from e42_proxy import MultiViewMatFreeProxy, N_PIX, PROFILES_BOUNDS, eval_matfree_brdf
from e42_solver import asym_huber_censored_log_loss, make_censored_target, read_pool
from e42_defect_gn import huber_eval
from e43_host import E43_WORK, e43_overlay, make_x_rig

PROXY_CACHE_DIR = Path(os.environ.get('E42_PROXY_CACHE', str(ROOT / 'tmp/e42-o/proxy_cache')))
LO_C, HI_C = 0.01, 8.0
LO_R, HI_R = 2.0, 14.0


def urp_attenuation_var_range(d2, rng):
    """Exact differentiable URP point light attenuation with per-lamp variable range rng: (..., K)."""
    r2 = (rng * rng).clamp_min(1e-4)
    f = d2 / r2
    smooth = (1.0 - f * f).clamp_min(0.0).square()
    return smooth / d2.clamp_min(1e-4)


def lamp_contributions_rgb(proxy, pos, rgb, rng, sigma_deg=3.0, tau_r=0.035,
                           beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
    delta = pos[None, :, :] - proxy.x[:, None, :]
    d2 = delta.square().sum(-1)
    d = d2.clamp_min(1e-10).sqrt()
    om = delta / d[..., None]
    att = urp_attenuation_var_range(d2, rng[None, :])
    v_sh = proxy.vis(om, d, sigma_deg=sigma_deg, tau_r=tau_r)
    brdf = eval_matfree_brdf(
        om, proxy.wo, proxy.ns, proxy.w_lin, proxy.w_ramp, proxy.tau_r,
        proxy.cs, proxy.alp, proxy.cg, proxy.ug, proxy.kap, knots=proxy.knots,
        beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
    )
    return (att * v_sh)[..., None] * rgb[None, :, :] * brdf


def linear_rgb(proxy, pos, rgb, rng, sigma_deg=3.0, tau_r=0.035,
               beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
    return proxy.dark + lamp_contributions_rgb(
        proxy, pos, rgb, rng, sigma_deg=sigma_deg, tau_r=tau_r,
        beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
    ).sum(dim=1)


@torch.no_grad()
def render_pool_rgb_basis(proxy, pool_xyz, range_ref=6.5, chunk=32, sigma_deg=4.5, tau_r=0.08,
                          beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
    p_len = len(pool_xyz)
    pts = torch.as_tensor(pool_xyz, dtype=torch.float32)
    ones_rgb = torch.ones((p_len, 3), dtype=torch.float32)
    rngs = torch.full((p_len,), range_ref, dtype=torch.float32)
    out = []
    for i in range(0, p_len, chunk):
        c = lamp_contributions_rgb(
            proxy, pts[i:i+chunk], ones_rgb[i:i+chunk], rngs[i:i+chunk],
            sigma_deg=sigma_deg, tau_r=tau_r, beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
        )
        out.append(c.permute(1, 0, 2))
    return torch.cat(out, dim=0)


@torch.no_grad()
def solve_group_sparse_rgb_bb(c_pool, d_vec, log_tgt, unsat, lam_vec, w_init,
                              iters=110, tau=0.10, delta_pos=0.25, delta_neg=None, w_max=HI_C):
    w = w_init.clone().clamp(0.0, w_max)
    m3 = float(d_vec.numel())
    d_pos_t = torch.tensor(delta_pos, dtype=torch.float32)
    d_neg_t = d_pos_t if delta_neg is None else delta_neg
    eps_g = 1e-4
    c_ch = [c_pool[:, :, c].contiguous() for c in range(3)]

    def obj_grad(wv):
        pred = d_vec.clone()
        for c in range(3):
            pred[:, c] = pred[:, c] + wv[:, c] @ c_ch[c]
        denom = pred.clamp_min(0.0) + tau
        r = torch.log1p(pred.clamp_min(0.0) / tau) - log_tgt
        r_eff = torch.where(unsat, r, r.clamp_max(0.0))
        d = torch.where(r_eff >= 0.0, d_pos_t, d_neg_t)
        inv_s = torch.rsqrt(1.0 + (r_eff / d).square())
        data_l = float((d * d * (1.0 / inv_s - 1.0)).mean())
        gnorm = torch.sqrt(wv.square().sum(dim=1) + eps_g * eps_g)
        reg_l = float((lam_vec * gnorm).sum())

        dloss_dr = (r_eff * inv_s) / m3
        dloss_dp = torch.where(unsat | (r < 0.0), dloss_dr / denom, torch.zeros_like(r))
        grad = torch.empty_like(wv)
        for c in range(3):
            grad[:, c] = c_ch[c] @ dloss_dp[:, c]
        grad = grad + (lam_vec / gnorm)[:, None] * wv
        return data_l + reg_l, grad

    f, g = obj_grad(w)
    step = 0.5 / max(float(g.norm()), 1e-4)
    for _ in range(iters):
        w_new = (w - step * g).clamp(0.0, w_max)
        dw = w_new - w
        if float(dw.abs().max()) < 1e-7:
            break
        f_new, g_new = obj_grad(w_new)
        s = step; bt = 0
        while f_new > f + 1e-4 * float((g * dw).sum()) and bt < 6:
            s *= 0.4
            w_new = (w - s * g).clamp(0.0, w_max)
            dw = w_new - w
            f_new, g_new = obj_grad(w_new)
            bt += 1
        dg = g_new - g
        denom_bb = float((dw * dg).sum())
        step = min(max(float((dw * dw).sum()) / denom_bb, 1e-4), 50.0) if denom_bb > 1e-12 else max(s * 1.2, 1e-3)
        w, f, g = w_new, f_new, g_new
    return w, f


def slide_rgb(proxy, log_tgt, unsat, pos_init, rgb_init, rng_init, bounds, steps=40,
              sigma_deg=4.5, tau_r=0.08, beta_spec=None, beta_sg=None, tau_ramp_floor=0.0,
              tau=0.08, delta_pos=0.25, delta_neg=None, lr_pos=0.075, lr_rgb=0.10, lr_rng=0.06, fit_range=True):
    lo, hi = torch.tensor(bounds[0], dtype=torch.float32), torch.tensor(bounds[1], dtype=torch.float32)
    pos = pos_init.detach().clone().clamp(lo, hi).requires_grad_(True)
    log_rgb = rgb_init.detach().clone().clamp(LO_C, HI_C).log().requires_grad_(True)
    log_rng = rng_init.detach().clone().clamp(LO_R, HI_R).log().requires_grad_(fit_range)

    pgs = [{'params': [pos], 'lr': lr_pos}, {'params': [log_rgb], 'lr': lr_rgb}]
    if fit_range:
        pgs.append({'params': [log_rng], 'lr': lr_rng})
    opt = torch.optim.Adam(pgs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_pos * 0.08)

    best_l = float('inf')
    best_pos = pos.detach().clone()
    best_rgb = log_rgb.detach().exp().clone()
    best_rng = log_rng.detach().exp().clone()

    for _ in range(steps):
        opt.zero_grad()
        rgb = log_rgb.exp()
        rng = log_rng.exp()
        pred = linear_rgb(proxy, pos, rgb, rng, sigma_deg=sigma_deg, tau_r=tau_r,
                          beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor)
        loss = asym_huber_censored_log_loss(pred, log_tgt, unsat, tau=tau, delta_pos=delta_pos, delta_neg=delta_neg)
        val = float(loss.detach())
        if val < best_l:
            best_l = val; best_pos = pos.detach().clone(); best_rgb = rgb.detach().clone(); best_rng = rng.detach().clone()
        loss.backward()
        params_clip = [pos, log_rgb, log_rng] if fit_range else [pos, log_rgb]
        torch.nn.utils.clip_grad_norm_(params_clip, max_norm=2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            pos.clamp_(lo, hi)
            log_rgb.clamp_(math.log(LO_C), math.log(HI_C))
            if fit_range:
                log_rng.clamp_(math.log(LO_R), math.log(HI_R))
    with torch.no_grad():
        val = float(asym_huber_censored_log_loss(
            linear_rgb(proxy, pos, log_rgb.exp(), log_rng.exp(), sigma_deg=sigma_deg, tau_r=tau_r,
                       beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor),
            log_tgt, unsat, tau=tau, delta_pos=delta_pos, delta_neg=delta_neg))
        if val < best_l:
            best_l = val; best_pos = pos.detach().clone(); best_rgb = log_rgb.detach().exp().clone(); best_rng = log_rng.detach().exp().clone()
    return best_pos, best_rgb, best_rng, best_l


@torch.no_grad()
def fw_rgb_birth_oracle(base_lin, c_pool, col_norm, pool_xyz, log_tgt, unsat, existing_pos=None,
                        tau=0.06, delta_pos=0.25, top_m=10, min_sep=0.25):
    m3 = float(base_lin.numel())
    r = torch.log1p(base_lin.clamp_min(0.0) / tau) - log_tgt
    r_eff = torch.where(unsat, r, r.clamp_max(0.0))
    dloss_dr = (r_eff * torch.rsqrt(1.0 + (r_eff / delta_pos).square())) / m3
    dloss_dp = torch.where(unsat | (r < 0.0), dloss_dr / (base_lin.clamp_min(0.0) + tau), torch.zeros_like(r))

    neg_g = torch.empty((len(pool_xyz), 3), dtype=torch.float32)
    for c in range(3):
        neg_g[:, c] = -(c_pool[:, :, c] @ dloss_dp[:, c])
    scores = neg_g.clamp_min(0.0).norm(dim=1) / col_norm.clamp_min(1e-4)

    if existing_pos is not None and len(existing_pos) > 0:
        dmin = torch.cdist(torch.as_tensor(pool_xyz, dtype=torch.float32), existing_pos).min(dim=1).values
        scores = torch.where(dmin < min_sep, torch.full_like(scores, -1e9), scores)

    top_idx = torch.topk(scores, min(top_m, len(scores))).indices.tolist()
    best_l = float('inf'); best_idx = top_idx[0]; best_rgb = torch.tensor([0.5, 0.5, 0.5])
    grid = [0.15, 0.45, 0.90, 1.60, 2.60]

    for idx in top_idx:
        col = c_pool[idx]
        g_dir = neg_g[idx].clamp_min(0.02)
        g_dir = g_dir / g_dir.max().clamp_min(1e-6)
        best_s = 0.5; best_s_l = float('inf')
        for s_try in grid:
            l_try = float(asym_huber_censored_log_loss(base_lin + (s_try * g_dir)[None] * col, log_tgt, unsat, tau=tau, delta_pos=delta_pos))
            if l_try < best_s_l:
                best_s_l = l_try; best_s = s_try
        rgb_try = (best_s * g_dir).clone()
        for c in range(3):
            b_v = float(rgb_try[c]); b_cl = best_s_l
            for mult in [0.4, 0.7, 1.35, 1.8]:
                cand = rgb_try.clone(); cand[c] = min(max(b_v * mult, LO_C), HI_C)
                l_c = float(asym_huber_censored_log_loss(base_lin + cand[None] * col, log_tgt, unsat, tau=tau, delta_pos=delta_pos))
                if l_c < b_cl:
                    b_cl = l_c; b_v = float(cand[c])
            rgb_try[c] = b_v; best_s_l = b_cl
        if best_s_l < best_l:
            best_l = best_s_l; best_idx = idx; best_rgb = rgb_try.clone()
    return torch.as_tensor(pool_xyz[best_idx], dtype=torch.float32), best_rgb, best_l


@torch.no_grad()
def propose_rgb_dipole_split(proxy_sub, pos, rgb, rng, bounds, log_tgt, unsat,
                             sigma_deg=4.0, tau_r=0.06, tau=0.06, delta_pos=0.25, eps_probe=0.12, split_sep=0.20):
    k_n = len(pos)
    lo, hi = torch.tensor(bounds[0], dtype=torch.float32), torch.tensor(bounds[1], dtype=torch.float32)
    contrib = lamp_contributions_rgb(proxy_sub, pos, rgb, rng, sigma_deg=sigma_deg, tau_r=tau_r)
    tot_lin = proxy_sub.dark + contrib.sum(dim=1)
    m3 = float(tot_lin.numel())
    r = torch.log1p(tot_lin.clamp_min(0.0) / tau) - log_tgt
    r_eff = torch.where(unsat, r, r.clamp_max(0.0))
    dloss_dr = (r_eff * torch.rsqrt(1.0 + (r_eff / delta_pos).square())) / m3
    g_lin = torch.where(unsat | (r < 0.0), dloss_dr / (tot_lin.clamp_min(0.0) + tau), torch.zeros_like(r))

    axes = torch.tensor([
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [0.7071, 0.7071, 0.0], [0.7071, -0.7071, 0.0],
        [0.7071, 0.0, 0.7071], [0.7071, 0.0, -0.7071],
        [0.0, 0.7071, 0.7071], [0.0, 0.7071, -0.7071],
    ], dtype=torch.float32)

    probe_pos, probe_rgb, probe_rng, meta = [], [], [], []
    for m in range(k_n):
        if float(rgb[m].max()) < 0.35:
            continue
        pm = pos[m]
        for ax in axes:
            probe_pos.append((pm + eps_probe * ax).clamp(lo + 1e-3, hi - 1e-3))
            probe_pos.append((pm - eps_probe * ax).clamp(lo + 1e-3, hi - 1e-3))
            probe_rgb.append(rgb[m]); probe_rgb.append(rgb[m])
            probe_rng.append(rng[m]); probe_rng.append(rng[m])
            meta.append((m, ax))
    if not meta:
        return None
    p_pos_t = torch.stack(probe_pos); p_rgb_t = torch.stack(probe_rgb); p_rng_t = torch.stack(probe_rng)
    p_cs = [lamp_contributions_rgb(proxy_sub, p_pos_t[i0:i0+36], p_rgb_t[i0:i0+36], p_rng_t[i0:i0+36],
                                   sigma_deg=sigma_deg, tau_r=tau_r) for i0 in range(0, len(p_pos_t), 36)]
    p_c = torch.cat(p_cs, dim=1)

    best_sc = 0.0; best_m = None; best_ax = None
    for idx_c, (m, ax) in enumerate(meta):
        d2_c = 0.5 * (p_c[:, 2 * idx_c] + p_c[:, 2 * idx_c + 1]) - contrib[:, m]
        sc = float((g_lin * d2_c).sum())
        if sc < best_sc:
            best_sc = sc; best_m = m; best_ax = ax
    if best_m is None:
        return None
    pm = pos[best_m]; rh = (rgb[best_m] * 0.5).clamp_min(LO_C); rm = rng[best_m]
    p1 = (pm + split_sep * best_ax).clamp(lo + 1e-3, hi - 1e-3)
    p2 = (pm - split_sep * best_ax).clamp(lo + 1e-3, hi - 1e-3)
    keep = [j for j in range(k_n) if j != best_m]
    return best_sc, torch.cat([pos[keep], p1[None], p2[None]], 0), torch.cat([rgb[keep], rh[None], rh[None]], 0), torch.cat([rng[keep], rm[None], rm[None]], 0)


def mdl_score(loss, k_n, eps0=4.0e-4, beta_mdl=0.065):
    return math.log(max(loss, 0.0) + eps0) + beta_mdl * k_n


def solve_unknown_k_rgb(proxy_full, proxy_sub, pool_xyz, c_pool_s1, c_pool_full, y_disp_full, bounds,
                        k_max=16, tau_s1=0.10, tau_s2=0.06, delta_pos=0.25, eps0=4.0e-4, beta_mdl=0.065):
    t0 = time.perf_counter()
    lt1_full, un1_full = make_censored_target(y_disp_full, tau=tau_s1)
    lt2_full, un2_full = make_censored_target(y_disp_full, tau=tau_s2)
    lt1_sub, un1_sub = lt1_full[::5], un1_full[::5]
    lt2_sub, un2_sub = lt2_full[::5], un2_full[::5]

    bs1, bg1, af1 = proxy_sub.nyquist_gates(alpha_nyq=0.20, kappa_nyq=20.0)
    dneg_s1 = (0.03 + (delta_pos - 0.03) * af1)[:, None].expand(-1, 3)
    tr_floor_s1 = 0.12

    col_norm_s1 = torch.log1p(c_pool_s1.clamp_min(0.0) / tau_s1).reshape(len(pool_xyz), -1).norm(dim=1).clamp_min(1e-4)
    col_scale_s1 = col_norm_s1 / math.sqrt(proxy_sub.dark.numel())
    col_norm_s1_t2 = torch.log1p(c_pool_s1.clamp_min(0.0) / tau_s2).reshape(len(pool_xyz), -1).norm(dim=1).clamp_min(1e-4)
    col_norm_full_t2 = torch.log1p(c_pool_full.clamp_min(0.0) / tau_s2).reshape(len(pool_xyz), -1).norm(dim=1).clamp_min(1e-4)

    w0 = torch.full((len(pool_xyz), 3), 0.03, dtype=torch.float32)
    w0, _ = solve_group_sparse_rgb_bb(c_pool_s1, proxy_sub.dark, lt1_sub, un1_sub, 2e-6 * col_scale_s1, w0,
                                      iters=110, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1)
    w = w0.clone()
    for _ in range(2):
        gn = w.norm(dim=1) * col_scale_s1
        lam_v = 1.2e-4 * col_scale_s1 / (gn + 0.008)
        w, _ = solve_group_sparse_rgb_bb(c_pool_s1, proxy_sub.dark, lt1_sub, un1_sub, lam_v, w,
                                         iters=80, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1)

    gn_np = (w.norm(dim=1) * col_scale_s1).numpy()
    wmax_np = w.max(dim=1).values.numpy()
    active = np.flatnonzero((wmax_np > 0.03) & (gn_np > 0.0012))
    if len(active) > 22:
        active = active[np.argsort(-gn_np[active])[:22]]
    if len(active) < 8:
        gn0 = (w0.norm(dim=1) * col_scale_s1).numpy()
        active = np.argsort(-gn0)[:min(14, len(pool_xyz))]
        w_use = np.maximum(w.numpy()[active], w0.numpy()[active])
    else:
        w_use = w.numpy()[active]

    pos = torch.as_tensor(pool_xyz[active], dtype=torch.float32)
    rgb = torch.as_tensor(np.clip(w_use, LO_C, HI_C), dtype=torch.float32)
    rng = torch.full((len(active),), 6.5, dtype=torch.float32)
    n_seed = len(active)

    pos, rgb, rng, _ = slide_rgb(proxy_sub, lt1_sub, un1_sub, pos, rgb, rng, bounds,
                                 steps=38, sigma_deg=6.0, tau_r=0.15, beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=tr_floor_s1,
                                 tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, fit_range=False)

    while len(pos) > 2:
        m_cur = len(pos)
        with torch.no_grad():
            contrib = lamp_contributions_rgb(proxy_sub, pos, rgb, rng, sigma_deg=5.0, tau_r=0.10,
                                             beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=tr_floor_s1)
            tot_lin = proxy_sub.dark + contrib.sum(dim=1)
            cur_l1 = float(asym_huber_censored_log_loss(tot_lin, lt1_sub, un1_sub, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
            cur_mdl = mdl_score(cur_l1, m_cur, eps0=eps0, beta_mdl=beta_mdl)
            dmat = torch.cdist(pos, pos) + torch.eye(m_cur) * 1e6

            if float(dmat.min()) < 0.16:
                fi = int(dmat.argmin()); i, j = fi // m_cur, fi % m_cur
                wi, wj = float(rgb[i].norm()), float(rgb[j].norm())
                p_new = (wi * pos[i] + wj * pos[j]) / max(wi + wj, 1e-6)
                rgb_new = (rgb[i] + rgb[j]).clamp(LO_C, HI_C)
                rng_new = (wi * rng[i] + wj * rng[j]) / max(wi + wj, 1e-6)
                keep = [k for k in range(m_cur) if k not in (i, j)]
                pos = torch.cat([pos[keep], p_new[None]])
                rgb = torch.cat([rgb[keep], rgb_new[None]])
                rng = torch.cat([rng[keep], rng_new[None]])
                continue

            best_l = float('inf'); best_state = None
            for i in range(m_cur):
                l_try = float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt1_sub, un1_sub,
                                                           tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                if l_try < best_l:
                    keep = [k for k in range(m_cur) if k != i]
                    best_l = l_try; best_state = (pos[keep], rgb[keep], rng[keep])

            pairs = [(i, j) for i in range(m_cur) for j in range(i + 1, m_cur) if float(dmat[i, j]) < 1.35]
            if pairs:
                m_pos, m_rgb, m_rng = [], [], []
                for i, j in pairs:
                    wi, wj = float(rgb[i].norm()), float(rgb[j].norm())
                    m_pos.append((wi * pos[i] + wj * pos[j]) / max(wi + wj, 1e-6))
                    m_rgb.append((rgb[i] + rgb[j]).clamp(LO_C, HI_C))
                    m_rng.append((wi * rng[i] + wj * rng[j]) / max(wi + wj, 1e-6))
                m_pos_t = torch.stack(m_pos); m_rgb_t = torch.stack(m_rgb); m_rng_t = torch.stack(m_rng)
                m_c = lamp_contributions_rgb(proxy_sub, m_pos_t, m_rgb_t, m_rng_t, sigma_deg=5.0, tau_r=0.10,
                                             beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=tr_floor_s1)
                for pi, (i, j) in enumerate(pairs):
                    l_try = float(asym_huber_censored_log_loss(tot_lin - contrib[:, i] - contrib[:, j] + m_c[:, pi],
                                                               lt1_sub, un1_sub, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                    if l_try < best_l:
                        keep = [k for k in range(m_cur) if k not in (i, j)]
                        best_l = l_try
                        best_state = (torch.cat([pos[keep], m_pos_t[pi:pi+1]]),
                                      torch.cat([rgb[keep], m_rgb_t[pi:pi+1]]),
                                      torch.cat([rng[keep], m_rng_t[pi:pi+1]]))

        if m_cur <= k_max and mdl_score(best_l, m_cur - 1, eps0=eps0, beta_mdl=beta_mdl) >= cur_mdl:
            break
        pos, rgb, rng = best_state
        pos, rgb, rng, _ = slide_rgb(proxy_sub, lt1_sub, un1_sub, pos, rgb, rng, bounds,
                                     steps=14, sigma_deg=5.0, tau_r=0.10, beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=tr_floor_s1,
                                     tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, lr_pos=0.05, lr_rgb=0.08, fit_range=False)

    pos, rgb, rng, cur_l2 = slide_rgb(proxy_sub, lt2_sub, un2_sub, pos, rgb, rng, bounds,
                                      steps=50, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos,
                                      lr_pos=0.06, lr_rgb=0.09, lr_rng=0.07, fit_range=True)
    n_birth = 0; n_prune = 0; n_split = 0; n_reloc = 0

    for _sweep in range(5):
        k_cur = len(pos)
        cur_mdl = mdl_score(cur_l2, k_cur, eps0=eps0, beta_mdl=beta_mdl)
        changed = False

        if k_cur > 2:
            with torch.no_grad():
                contrib = lamp_contributions_rgb(proxy_sub, pos, rgb, rng, sigma_deg=4.0, tau_r=0.06)
                tot_lin = proxy_sub.dark + contrib.sum(dim=1)
                loo = [float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos))
                       for i in range(k_cur)]
            weakest = int(np.argmin(loo))
            keep = [j for j in range(k_cur) if j != weakest]
            if mdl_score(loo[weakest], k_cur - 1, eps0=eps0, beta_mdl=beta_mdl) < cur_mdl:
                p_pr, c_pr, r_pr, l_pr = slide_rgb(proxy_sub, lt2_sub, un2_sub, pos[keep], rgb[keep], rng[keep], bounds,
                                                   steps=30, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos, lr_pos=0.04, lr_rgb=0.07, lr_rng=0.05)
                if mdl_score(l_pr, k_cur - 1, eps0=eps0, beta_mdl=beta_mdl) < cur_mdl:
                    pos, rgb, rng, cur_l2 = p_pr, c_pr, r_pr, l_pr
                    n_prune += 1; changed = True; continue

        best_mdl_cand = cur_mdl
        best_action = None
        if k_cur < k_max:
            with torch.no_grad():
                base_cur = linear_rgb(proxy_sub, pos, rgb, rng, sigma_deg=4.0, tau_r=0.06)
                p1, c1, l1 = fw_rgb_birth_oracle(base_cur, c_pool_s1, col_norm_s1_t2, pool_xyz, lt2_sub, un2_sub, existing_pos=pos, tau=tau_s2, delta_pos=delta_pos)
                p2, c2, l2 = fw_rgb_birth_oracle(base_cur, c_pool_full, col_norm_full_t2, pool_xyz, lt2_sub, un2_sub, existing_pos=pos, tau=tau_s2, delta_pos=delta_pos)
                p_new, c_new = (p1, c1) if l1 <= l2 else (p2, c2)
            bp, bc, br, bl = slide_rgb(proxy_sub, lt2_sub, un2_sub,
                                       torch.cat([pos, p_new[None]]), torch.cat([rgb, c_new[None]]),
                                       torch.cat([rng, torch.tensor([6.0])]), bounds,
                                       steps=40, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos, lr_pos=0.055, lr_rgb=0.085, lr_rng=0.06)
            bm = mdl_score(bl, k_cur + 1, eps0=eps0, beta_mdl=beta_mdl)
            if bm < best_mdl_cand - 0.005:
                best_mdl_cand = bm; best_action = ('birth', bp, bc, br, bl)

            sp_prop = propose_rgb_dipole_split(proxy_sub, pos, rgb, rng, bounds, lt2_sub, un2_sub, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos)
            if sp_prop is not None:
                _sc, sp0, sc0, sr0 = sp_prop
                sp, sc, sr, sl = slide_rgb(proxy_sub, lt2_sub, un2_sub, sp0, sc0, sr0, bounds,
                                           steps=42, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos, lr_pos=0.055, lr_rgb=0.085, lr_rng=0.06)
                sm = mdl_score(sl, k_cur + 1, eps0=eps0, beta_mdl=beta_mdl)
                if sm < best_mdl_cand - 0.005:
                    best_mdl_cand = sm; best_action = ('split', sp, sc, sr, sl)

        with torch.no_grad():
            contrib = lamp_contributions_rgb(proxy_sub, pos, rgb, rng, sigma_deg=4.0, tau_r=0.06)
            tot_lin = proxy_sub.dark + contrib.sum(dim=1)
            loo = [float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos)) for i in range(k_cur)]
        slot = int(np.argmin(loo))
        keep = [j for j in range(k_cur) if j != slot]
        with torch.no_grad():
            base_m = linear_rgb(proxy_sub, pos[keep], rgb[keep], rng[keep], sigma_deg=4.0, tau_r=0.06)
            pr1, cr1, lr1 = fw_rgb_birth_oracle(base_m, c_pool_s1, col_norm_s1_t2, pool_xyz, lt2_sub, un2_sub, existing_pos=pos[keep], tau=tau_s2, delta_pos=delta_pos)
            pr2, cr2, lr2 = fw_rgb_birth_oracle(base_m, c_pool_full, col_norm_full_t2, pool_xyz, lt2_sub, un2_sub, existing_pos=pos[keep], tau=tau_s2, delta_pos=delta_pos)
            pr_n, cr_n = (pr1, cr1) if lr1 <= lr2 else (pr2, cr2)
        if float(torch.norm(pr_n - pos[slot])) > 0.30:
            rp, rc, rr, rl = slide_rgb(proxy_sub, lt2_sub, un2_sub,
                                       torch.cat([pos[keep], pr_n[None]]), torch.cat([rgb[keep], cr_n[None]]),
                                       torch.cat([rng[keep], torch.tensor([6.0])]), bounds,
                                       steps=38, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos, lr_pos=0.055, lr_rgb=0.085, lr_rng=0.06)
            rm = mdl_score(rl, k_cur, eps0=eps0, beta_mdl=beta_mdl)
            if rl < cur_l2 * 0.98 and rm < best_mdl_cand:
                best_mdl_cand = rm; best_action = ('reloc', rp, rc, rr, rl)

        if best_action is not None:
            kind, pos, rgb, rng, cur_l2 = best_action
            if kind == 'birth': n_birth += 1
            elif kind == 'split': n_split += 1
            else: n_reloc += 1
            changed = True
        if not changed:
            break

    proxy_mid = proxy_full.subset(stride=2)
    pos, rgb, rng, fin_l = slide_rgb(proxy_mid, lt2_full[::2], un2_full[::2], pos, rgb, rng, bounds,
                                     steps=65, sigma_deg=3.0, tau_r=0.035, tau=tau_s2, delta_pos=delta_pos,
                                     lr_pos=0.025, lr_rgb=0.04, lr_rng=0.035, fit_range=True)

    lights = [[float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]),
               float(rgb[i, 0]), float(rgb[i, 1]), float(rgb[i, 2]), float(rng[i])] for i in range(len(pos))]
    return lights, dict(n_seed=n_seed, k_est=len(lights), n_birth=n_birth, n_prune=n_prune, n_split=n_split, n_reloc=n_reloc,
                        proxy_loss=fin_l, proxy_s=time.perf_counter() - t0)


def proxy_jacobian_7k(proxy_sub, pos, rgb, rng, lin_nat_sub, tau=0.06, sigma_deg=3.0, tau_r=0.035, eps_p=0.015, eps_r=0.04):
    k_n = len(pos)
    with torch.no_grad():
        contrib = lamp_contributions_rgb(proxy_sub, pos, rgb, rng, sigma_deg=sigma_deg, tau_r=tau_r)
        inv_denom = 1.0 / (lin_nat_sub.clamp_min(0.0) + tau)
        j_mat = torch.zeros((lin_nat_sub.numel(), 7 * k_n), dtype=torch.float32)

        for k in range(k_n):
            for c in range(3):
                col_img = torch.zeros_like(lin_nat_sub)
                col_img[:, c] = contrib[:, k, c] * inv_denom[:, c]
                j_mat[:, 7 * k + 3 + c] = col_img.reshape(-1)

            p_pr = pos[k:k+1].repeat(8, 1)
            r_pr = rng[k:k+1].repeat(8)
            for ax in range(3):
                p_pr[2 * ax, ax] += eps_p
                p_pr[2 * ax + 1, ax] -= eps_p
            r_pr[6] = rng[k] * math.exp(eps_r)
            r_pr[7] = rng[k] * math.exp(-eps_r)
            c_pr = lamp_contributions_rgb(proxy_sub, p_pr, rgb[k:k+1].repeat(8, 1), r_pr, sigma_deg=sigma_deg, tau_r=tau_r)
            for ax in range(3):
                d_i = (c_pr[:, 2 * ax] - c_pr[:, 2 * ax + 1]) / (2.0 * eps_p)
                j_mat[:, 7 * k + ax] = (d_i * inv_denom).reshape(-1)
            d_ir = (c_pr[:, 6] - c_pr[:, 7]) / (2.0 * eps_r)
            j_mat[:, 7 * k + 6] = (d_ir * inv_denom).reshape(-1)
    return j_mat


def run_e43_native_gn(name, mat_c, pf, init_lights, disp_target, work_dir=E43_WORK, max_iters=20, tau=0.06, delta=0.25):
    ps = pf.subset(stride=2)
    lo = np.array(PROFILES_BOUNDS['alchemist'][0], dtype=np.float32)
    hi = np.array(PROFILES_BOUNDS['alchemist'][1], dtype=np.float32)
    samples = np.concatenate([pf.ids_list[i] + i * N_PIX for i in range(3)]).tolist()
    ch_count = len(samples) * 3
    header_bytes = 1024
    k_n = len(init_lights)

    work = Path(work_dir) / 'defect_work' / f'{name}-{int(time.time())}'
    work.mkdir(parents=True, exist_ok=True)
    ack = work / 'alchemist' / 'live' / 'eval.bin'
    status = []

    def launch():
        try:
            t = host.cfg('alchemist', 'live', mat_c, T, x_samples=samples)
            t['k'] = max(k_n, 16)
            host.jobs(work, 'alchemist', 'e43eval', [t])
        except BaseException as e:
            status.append(e)

    lt_full, un_full = make_censored_target(disp_target, tau=tau)
    lt_flat, un_flat = lt_full.reshape(-1), un_full.reshape(-1)
    lt_sub, un_sub = lt_full[::2].reshape(-1), un_full[::2].reshape(-1)

    arr = np.asarray(init_lights, dtype=np.float32)
    pos = np.clip(arr[:, :3].copy(), lo + 1e-4, hi - 1e-4)
    rgb = np.clip(arr[:, 3:6].copy(), LO_C, HI_C)
    rng_v = np.clip(arr[:, 6].copy(), LO_R, HI_R)

    t_start = time.perf_counter()
    with staged(P, e43_overlay()):
        th = threading.Thread(target=launch)
        th.start()
        t0 = time.monotonic()
        while not (ack.exists() and ack.stat().st_size >= header_bytes + ch_count * 4):
            if not th.is_alive() or time.monotonic() - t0 > 180:
                raise RuntimeError(f'E43RgbEval startup failed: {status}')
            time.sleep(0.01)
        time.sleep(0.25)
        try:
            with ack.open('r+b') as f, mmap.mmap(f.fileno(), header_bytes + ch_count * 4) as ch:
                while ch[0] != 1:
                    if not th.is_alive(): raise RuntimeError(f'E43RgbEval exited early: {status}')
                    time.sleep(0.001)

                def eval_native(p_np, c_np, r_np):
                    kk = len(p_np)
                    buf = np.column_stack([p_np, c_np, r_np]).astype('<f4')
                    ch[8:12] = struct.pack('<i', kk)
                    ch[16:16 + kk * 28] = buf.tobytes()
                    ch[0:4] = struct.pack('<i', 2)
                    while ch[0] != 1:
                        if not th.is_alive(): raise RuntimeError(f'E43RgbEval exited during query: {status}')
                        time.sleep(0.0005)
                    mask = struct.unpack('<i', ch[4:8])[0]
                    if mask != ((1 << kk) - 1):
                        return False, None, mask
                    raw = np.frombuffer(ch[header_bytes:header_bytes + ch_count * 4], dtype='<f4').copy()
                    return True, torch.from_numpy(raw).reshape(30000, 3), mask

                ok, lin0, mask0 = eval_native(pos, rgb, rng_v)
                n_proj = 0
                if not ok:
                    gen = np.random.default_rng(7)
                    for bi in range(k_n):
                        if mask0 & (1 << bi): continue
                        orig = pos[bi].copy()
                        for rad in [0.05, 0.12, 0.22, 0.35, 0.55]:
                            found = False
                            for _ in range(16):
                                dv = gen.normal(size=3).astype(np.float32); dv /= max(np.linalg.norm(dv), 1e-8)
                                pos[bi] = np.clip(orig + rad * dv, lo + 1e-4, hi - 1e-4)
                                ok, lin0, mask0 = eval_native(pos, rgb, rng_v)
                                if mask0 & (1 << bi):
                                    n_proj += 1; found = True; break
                            if found: break
                    ok, lin0, mask0 = eval_native(pos, rgb, rng_v)
                assert ok, f'Illegal initial E43 rig for {name}: mask={mask0}'

                cur_loss, _, _ = huber_eval(lin0.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                init_loss = cur_loss
                lin_cur = lin0
                lam = 0.08
                n_evals = 1; n_acc = 0

                for _it in range(max_iters):
                    _, r_sub, w_sub = huber_eval(lin_cur[::2].reshape(-1), lt_sub, un_sub, tau=tau, delta=delta)
                    sw = w_sub * (un_sub | (r_sub < 0.0)).float()
                    eps_p = 0.018 if cur_loss > 4e-4 else 0.008
                    j_mat = proxy_jacobian_7k(ps, torch.from_numpy(pos), torch.from_numpy(rgb), torch.from_numpy(rng_v),
                                              lin_cur[::2], tau=tau, eps_p=eps_p)
                    jw = j_mat * sw[:, None]
                    h_mat = (jw.T @ j_mat).double().numpy()
                    g_vec = (jw.T @ r_sub).double().numpy()
                    diag_h = np.maximum(np.diag(h_mat), 1e-6)

                    accepted = False
                    for _try in range(7):
                        h_damp = h_mat + lam * np.diag(diag_h) + 1e-4 * np.eye(7 * k_n)
                        try:
                            step = -np.linalg.solve(h_damp, g_vec)
                        except np.linalg.LinAlgError:
                            lam *= 5.0; continue
                        sm = step.reshape(k_n, 7)
                        pn = np.linalg.norm(sm[:, :3], axis=1, keepdims=True)
                        sm[:, :3] *= np.minimum(1.0, 0.16 / np.maximum(pn, 1e-12))
                        sm[:, 3:6] = np.clip(sm[:, 3:6], -0.30, 0.30)
                        sm[:, 6] = np.clip(sm[:, 6], -0.25, 0.25)

                        p_try = np.clip(pos + sm[:, :3].astype(np.float32), lo + 1e-4, hi - 1e-4)
                        c_try = np.clip(rgb * np.exp(sm[:, 3:6].astype(np.float32)), LO_C, HI_C)
                        r_try = np.clip(rng_v * np.exp(sm[:, 6].astype(np.float32)), LO_R, HI_R)

                        ok_t, lin_t, _ = eval_native(p_try, c_try, r_try)
                        n_evals += 1
                        if ok_t:
                            l_t, _, _ = huber_eval(lin_t.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                            if l_t < cur_loss - 1e-7:
                                pos, rgb, rng_v, lin_cur, cur_loss = p_try, c_try, r_try, lin_t, l_t
                                lam = max(lam * 0.45, 5e-3)
                                n_acc += 1; accepted = True; break
                        lam = min(lam * 4.0, 1e4)
                    if not accepted:
                        break
                ch[:4] = struct.pack('<i', 3)
        finally:
            th.join()
        if status: raise status[0]

    final_lights = [[float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]),
                     float(rgb[i, 0]), float(rgb[i, 1]), float(rgb[i, 2]), float(rng_v[i])] for i in range(k_n)]
    return final_lights, dict(init_nat_loss=init_loss, final_nat_loss=cur_loss, nat_evals=n_evals,
                              accepted=n_acc, projected=n_proj, defect_s=time.perf_counter() - t_start)


def raw_rel(x, y):
    d = x.astype(float) - y
    b = (y.astype(float) ** 2).sum()
    return float(np.sqrt((d * d).sum() / b)) if b > 0 else 0.0


def main(work_dir=E43_WORK, cache_dir=PROXY_CACHE_DIR):
    os.chdir(ROOT)
    work_dir = Path(work_dir)
    benchmarks = json.loads((work_dir / 'benchmarks.json').read_text(encoding='utf-8'))
    pool_xyz = read_pool('alchemist')
    bounds = PROFILES_BOUNDS['alchemist']
    results = {}

    for name, cfg in benchmarks.items():
        mat_c = cfg['mat']
        gt_lights = np.asarray(cfg['lights'], dtype=np.float32)
        k_gt = len(gt_lights)
        cdir = work_dir if mat_c == 'S' else cache_dir
        pf = MultiViewMatFreeProxy('alchemist', mat_c, cache_dir=cdir)
        ps = pf.subset(stride=5)
        bs1, bg1, _ = ps.nyquist_gates()
        c_s1 = render_pool_rgb_basis(ps, pool_xyz, range_ref=6.5, sigma_deg=4.5, tau_r=0.08, beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=0.12)
        c_full = render_pool_rgb_basis(ps, pool_xyz, range_ref=6.5, sigma_deg=4.0, tau_r=0.06)

        y_full = np.fromfile(work_dir / f'{name}-disp3.rgb', '<f4').reshape(3, N_PIX, 3)
        y_disp = np.concatenate([y_full[i, pf.ids_list[i]] for i in range(3)], axis=0)

        est_proxy, pinfo = solve_unknown_k_rgb(pf, ps, pool_xyz, c_s1, c_full, y_disp, bounds)
        est_final, ginfo = run_e43_native_gn(name, mat_c, pf, est_proxy, y_disp, work_dir=work_dir)

        eval_root = work_dir / 'est_renders'
        with staged(P, e43_overlay()):
            x_rig = make_x_rig(est_final)
            t = host.cfg('alchemist', name, mat_c, T + H, x_rig=x_rig, x_edits=False)
            t['k'] = len(x_rig)
            host.jobs(eval_root, f'est-{name}', 'x-render', [t])

        f_est = frame(eval_root / f'est-{name}' / name, 'full')
        f_gt = frame(work_dir / 'gt_renders' / f'gt-{name}' / name, 'full')
        v0_raw, v3_raw, v4_raw = raw_rel(f_est[0], f_gt[0]), raw_rel(f_est[-2], f_gt[-2]), raw_rel(f_est[-1], f_gt[-1])
        psnr_v3 = float(-10.0 * math.log10(max(float(np.mean((display(torch.from_numpy(f_est[-2].copy())).numpy() - display(torch.from_numpy(f_gt[-2].copy())).numpy()) ** 2)), 1e-10)))
        psnr_v4 = float(-10.0 * math.log10(max(float(np.mean((display(torch.from_numpy(f_est[-1].copy())).numpy() - display(torch.from_numpy(f_gt[-1].copy())).numpy()) ** 2)), 1e-10)))

        est_arr = np.asarray(est_final, dtype=np.float32)
        dmat = np.linalg.norm(est_arr[:, None, :3] - gt_lights[None, :, :3], axis=-1)
        ri, ci = linear_sum_assignment(dmat)
        ds = dmat[ri, ci]
        cos_rgb, r_errs, rgb_rel = [], [], []
        for r_i, c_i in zip(ri, ci):
            u, v = est_arr[r_i, 3:6], gt_lights[c_i, 3:6]
            cos_rgb.append(float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-8)))
            rgb_rel.append(float(np.linalg.norm(u - v) / max(np.linalg.norm(v), 1e-8)))
            r_errs.append(float(abs(est_arr[r_i, 6] - gt_lights[c_i, 6])))
        rec = dict(
            mat=mat_c, k_gt=k_gt, V0_raw=v0_raw, V3_raw=v3_raw, V4_raw=v4_raw,
            worst_heldout_raw=max(v3_raw, v4_raw), PSNR_V3=psnr_v3, PSNR_V4=psnr_v4,
            d_mean=float(ds.mean()), d_med=float(np.median(ds)), d_max=float(ds.max()),
            n_5cm=int((ds <= 0.05).sum()), n_10cm=int((ds <= 0.10).sum()), n_20cm=int((ds <= 0.20).sum()),
            rgb_cosine=float(np.mean(cos_rgb)), rgb_rel_err=float(np.mean(rgb_rel)), range_mae=float(np.mean(r_errs)),
            lights=est_final, **pinfo, **ginfo,
        )
        results[name] = rec

    (work_dir / 'e43_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
