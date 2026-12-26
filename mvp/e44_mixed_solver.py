"""E44-O Unified Mixed Point + Spot + Optional Global Ambient Material-Free Solver & Native Unity Defect-GN.

Supports:
  - Unknown light count K and unknown per-light type (Point vs Spot)
  - Per-Point 7 DoF: (pos[3], rgb[3], range[1])
  - Per-Spot 11 effective DoF: (pos[3], rgb[3], range[1], unit_dir[S^2: 2], outer_deg[1], inner_ratio[1])
  - Optional Global Ambient RGB (3 DoF) toggled by `fit_global=True/False`:
      * fit_global=False: Known global environment / sky / directional light / baked GI baseline
      * fit_global=True : Unknown flat Global Ambient RGB jointly reconstructed alongside Mixed Point + Spot lights
                          using 1-frame 100% Material-Free measured ambient sensitivity g_amb(x)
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
from e42_proxy import MultiViewMatFreeProxy, N_PIX, PROFILES_BOUNDS, eval_matfree_brdf, unit
from e42_solver import asym_huber_censored_log_loss, make_censored_target, read_pool
from e42_defect_gn import huber_eval
from e43_solver import LO_C, HI_C, LO_R, HI_R, raw_rel, urp_attenuation_var_range
from e44_mixed_host import E43_WORK, E44_WORK, PROXY_CACHE_DIR, e44_overlay, make_mixed_x_rig

LO_OUT, HI_OUT = 22.0, 128.0
LO_IR, HI_IR = 0.15, 0.88


def fibonacci_sphere_dirs(n_dirs=20):
    """N uniform unit directions on S^2 (for N=20, max angular offset to any direction is ~24 deg)."""
    ga = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for i in range(n_dirs):
        y = 1.0 - (i + 0.5) * (2.0 / n_dirs)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * i
        dirs.append([math.cos(th) * r, y, math.sin(th) * r])
    arr = np.asarray(dirs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return torch.from_numpy(arr)


ICO_DIRS = fibonacci_sphere_dirs(20)


def spot_cone_atten(om, is_spot, spot_dir, outer_deg, inner_ratio, skirt_deg=0.0):
    """Exact differentiable URP AngleAttenuation with optional coarse-to-fine continuation skirt_deg -> 0."""
    if not bool(is_spot.any()):
        return torch.ones(om.shape[:2], dtype=om.dtype, device=om.device)
    d_u = unit(spot_dir)
    sdotl = -(om * d_u[None, :, :]).sum(dim=-1)
    out_eff = (outer_deg + skirt_deg).clamp(10.0, 175.0)
    in_eff = torch.minimum(outer_deg * inner_ratio, out_eff - 1.0).clamp_min(2.0)
    cos_out = torch.cos(out_eff * (math.pi / 360.0))
    cos_in = torch.cos(in_eff * (math.pi / 360.0))
    u = ((sdotl - cos_out[None, :]) / (cos_in - cos_out).clamp_min(1e-4)[None, :]).clamp(0.0, 1.0)
    cone = u * u
    return torch.where(is_spot[None, :], cone, torch.ones_like(cone))


def lamp_contributions_mixed(proxy, pos, rgb, rng, is_spot, spot_dir, outer_deg, inner_ratio,
                             sigma_deg=3.0, tau_r=0.035, beta_spec=None, beta_sg=None,
                             tau_ramp_floor=0.0, skirt_deg=0.0):
    delta = pos[None, :, :] - proxy.x[:, None, :]
    d2 = delta.square().sum(-1)
    d = d2.clamp_min(1e-10).sqrt()
    om = delta / d[..., None]
    att = urp_attenuation_var_range(d2, rng[None, :])
    v_sh = proxy.vis(om, d, sigma_deg=sigma_deg, tau_r=tau_r)
    cone = spot_cone_atten(om, is_spot, spot_dir, outer_deg, inner_ratio, skirt_deg=skirt_deg)
    brdf = eval_matfree_brdf(
        om, proxy.wo, proxy.ns, proxy.w_lin, proxy.w_ramp, proxy.tau_r,
        proxy.cs, proxy.alp, proxy.cg, proxy.ug, proxy.kap, knots=proxy.knots,
        beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
    )
    return (att * v_sh * cone)[..., None] * rgb[None, :, :] * brdf


def linear_mixed(proxy, dark_base, g_amb, amb_rgb, pos, rgb, rng, is_spot, spot_dir, outer_deg, inner_ratio,
                 sigma_deg=3.0, tau_r=0.035, beta_spec=None, beta_sg=None, tau_ramp_floor=0.0, skirt_deg=0.0):
    lin = dark_base
    if amb_rgb is not None and g_amb is not None:
        lin = lin + amb_rgb[None, :] * g_amb
    if len(pos) > 0:
        lin = lin + lamp_contributions_mixed(
            proxy, pos, rgb, rng, is_spot, spot_dir, outer_deg, inner_ratio,
            sigma_deg=sigma_deg, tau_r=tau_r, beta_spec=beta_spec, beta_sg=beta_sg,
            tau_ramp_floor=tau_ramp_floor, skirt_deg=skirt_deg,
        ).sum(dim=1)
    return lin


def farthest_subset_indices(pts_np, n_sub):
    idx = [0]
    for _ in range(min(n_sub, len(pts_np)) - 1):
        d = np.linalg.norm(pts_np[:, None, :] - pts_np[idx][None, :, :], axis=-1).min(axis=1)
        idx.append(int(np.argmax(d)))
    return np.asarray(idx, dtype=np.int64)


@torch.no_grad()
def build_mixed_dictionary(proxy_sub, pool_xyz, range_ref=6.5, n_spot_anchors=96,
                           outer_ref=64.0, inner_ref=26.0, sigma_deg=4.5, tau_r=0.08,
                           beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
    p_len = len(pool_xyz)
    pts = torch.as_tensor(pool_xyz, dtype=torch.float32)
    ones_rgb = torch.ones((p_len, 3), dtype=torch.float32)
    rngs = torch.full((p_len,), range_ref, dtype=torch.float32)
    no_spot = torch.zeros((p_len,), dtype=torch.bool)
    dummy_d = torch.zeros((p_len, 3), dtype=torch.float32); dummy_d[:, 1] = -1.0
    dummy_o = torch.full((p_len,), 60.0); dummy_ir = torch.full((p_len,), 0.5)

    out_pt = []
    for i in range(0, p_len, 32):
        c = lamp_contributions_mixed(
            proxy_sub, pts[i:i+32], ones_rgb[i:i+32], rngs[i:i+32],
            no_spot[i:i+32], dummy_d[i:i+32], dummy_o[i:i+32], dummy_ir[i:i+32],
            sigma_deg=sigma_deg, tau_r=tau_r, beta_spec=beta_spec, beta_sg=beta_sg,
            tau_ramp_floor=tau_ramp_floor, skirt_deg=0.0,
        )
        out_pt.append(c.permute(1, 0, 2))
    c_pt = torch.cat(out_pt, dim=0)

    n_dirs = len(ICO_DIRS)
    sp_anchor_idx = farthest_subset_indices(pool_xyz, n_spot_anchors)
    sp_pts = pts[sp_anchor_idx]
    om_sp = unit(sp_pts[None, :, :] - proxy_sub.x[:, None, :])

    cos_out = math.cos(outer_ref * math.pi / 360.0)
    cos_in = math.cos(inner_ref * math.pi / 360.0)
    inv_span = 1.0 / max(cos_in - cos_out, 1e-4)

    sdotl = -torch.einsum('mad,kd->mak', om_sp, ICO_DIRS)
    cone_sp = ((sdotl - cos_out) * inv_span).clamp(0.0, 1.0).square()
    c_sp = (c_pt[sp_anchor_idx][:, None, :, :] * cone_sp.permute(1, 2, 0)[..., None]).reshape(-1, len(proxy_sub.x), 3)

    c_all = torch.cat([c_pt, c_sp], dim=0)
    atom_pos = torch.cat([pts, sp_pts[:, None, :].expand(-1, n_dirs, -1).reshape(-1, 3)], dim=0)
    atom_is_spot = torch.cat([torch.zeros(p_len, dtype=torch.bool), torch.ones(len(c_sp), dtype=torch.bool)], dim=0)
    atom_dir = torch.cat([
        torch.tensor([[0.0, -1.0, 0.0]]).expand(p_len, -1),
        ICO_DIRS[None, :, :].expand(len(sp_anchor_idx), -1, -1).reshape(-1, 3),
    ], dim=0)
    return dict(c_all=c_all, c_pt=c_pt, sp_anchor_idx=sp_anchor_idx, om_sp=om_sp, n_dirs=n_dirs,
                atom_pos=atom_pos, atom_is_spot=atom_is_spot, atom_dir=atom_dir,
                n_pt=p_len, outer_ref=outer_ref, inner_ratio_ref=inner_ref / outer_ref)


@torch.no_grad()
def solve_mixed_group_sparse_bb(c_dict, d_vec, log_tgt, unsat, lam_vec, w_init,
                                iters=110, tau=0.10, delta_pos=0.25, delta_neg=None, w_max=HI_C):
    w = w_init.clone().clamp(0.0, w_max)
    m3 = float(d_vec.numel())
    d_pos_t = torch.tensor(delta_pos, dtype=torch.float32)
    d_neg_t = d_pos_t if delta_neg is None else delta_neg
    eps_g = 1e-4
    c_ch = [c_dict[:, :, c].contiguous() for c in range(3)]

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


class MixedRig:
    """Container for K mixed Point + Spot lights + optional Global Ambient RGB."""
    def __init__(self, pos, rgb, rng, is_spot, spot_dir, outer_deg, inner_ratio, amb_rgb=None):
        self.pos = pos.detach().clone().float()
        self.rgb = rgb.detach().clone().float()
        self.rng = rng.detach().clone().float()
        self.is_spot = is_spot.detach().clone().bool()
        self.spot_dir = unit(spot_dir.detach().clone().float())
        self.outer_deg = outer_deg.detach().clone().float()
        self.inner_ratio = inner_ratio.detach().clone().float()
        self.amb_rgb = None if amb_rgb is None else amb_rgb.detach().clone().float()

    def __len__(self):
        return len(self.pos)

    @property
    def n_spot(self):
        return int(self.is_spot.sum().item())

    @property
    def n_point(self):
        return len(self) - self.n_spot

    def clone(self):
        return MixedRig(self.pos, self.rgb, self.rng, self.is_spot, self.spot_dir, self.outer_deg, self.inner_ratio, self.amb_rgb)

    def subset(self, idx):
        return MixedRig(self.pos[idx], self.rgb[idx], self.rng[idx], self.is_spot[idx],
                        self.spot_dir[idx], self.outer_deg[idx], self.inner_ratio[idx], self.amb_rgb)

    def append_one(self, p, c, r, sp, d, o, ir):
        return MixedRig(
            torch.cat([self.pos, p[None]], dim=0),
            torch.cat([self.rgb, c[None]], dim=0),
            torch.cat([self.rng, torch.tensor([float(r)])], dim=0),
            torch.cat([self.is_spot, torch.tensor([bool(sp)])], dim=0),
            torch.cat([self.spot_dir, unit(d[None])], dim=0),
            torch.cat([self.outer_deg, torch.tensor([float(o)])], dim=0),
            torch.cat([self.inner_ratio, torch.tensor([float(ir)])], dim=0),
            self.amb_rgb,
        )

    def to_list(self):
        out = []
        for i in range(len(self)):
            o = float(self.outer_deg[i])
            ir = float(self.inner_ratio[i])
            out.append(dict(
                pos=[float(v) for v in self.pos[i]],
                rgb=[float(v) for v in self.rgb[i]],
                range=float(self.rng[i]),
                is_spot=bool(self.is_spot[i]),
                dir=[float(v) for v in self.spot_dir[i]],
                outer=o, inner=o * ir,
            ))
        return out


def mdl_mixed(loss, rig, eps0=1.2e-4, beta_pt=0.065, beta_sp=0.075):
    return math.log(max(loss, 0.0) + eps0) + beta_pt * rig.n_point + beta_sp * rig.n_spot


def slide_mixed(proxy, dark_base, g_amb, log_tgt, unsat, rig, bounds, steps=45,
                sigma_deg=4.0, tau_r=0.06, beta_spec=None, beta_sg=None, tau_ramp_floor=0.0, skirt_deg=0.0,
                tau=0.06, delta_pos=0.25, delta_neg=None, lr_pos=0.06, lr_rgb=0.09, lr_rng=0.06,
                lr_dir=0.08, lr_ang=0.06, lr_amb=0.025, fit_range=True, fit_global=False,
                hi_c=HI_C, hi_r=HI_R):
    lo, hi = torch.tensor(bounds[0], dtype=torch.float32), torch.tensor(bounds[1], dtype=torch.float32)
    pos = rig.pos.clone().clamp(lo, hi).requires_grad_(True)
    log_rgb = rig.rgb.clone().clamp(LO_C, hi_c).log().requires_grad_(True)
    log_rng = rig.rng.clone().clamp(LO_R, hi_r).log().requires_grad_(fit_range)
    has_spot = bool(rig.is_spot.any())
    s_dir = rig.spot_dir.clone().requires_grad_(has_spot)
    log_out = rig.outer_deg.clone().clamp(LO_OUT, HI_OUT).log().requires_grad_(has_spot)
    ir_param = rig.inner_ratio.clone().clamp(LO_IR, HI_IR).requires_grad_(has_spot)
    amb = None if not fit_global else rig.amb_rgb.clone().clamp(0.0, 1.0).requires_grad_(True)

    pgs = [{'params': [pos], 'lr': lr_pos}, {'params': [log_rgb], 'lr': lr_rgb}]
    if fit_range:
        pgs.append({'params': [log_rng], 'lr': lr_rng})
    if has_spot:
        pgs.append({'params': [s_dir], 'lr': lr_dir})
        pgs.append({'params': [log_out, ir_param], 'lr': lr_ang})
    if fit_global and amb is not None:
        pgs.append({'params': [amb], 'lr': lr_amb})

    opt = torch.optim.Adam(pgs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_pos * 0.08)
    best_l = float('inf'); best_rig = rig.clone()

    for _ in range(steps):
        opt.zero_grad()
        rgb, rng, out_d = log_rgb.exp(), log_rng.exp(), log_out.exp()
        pred = linear_mixed(proxy, dark_base, g_amb, amb, pos, rgb, rng, rig.is_spot, s_dir, out_d, ir_param,
                            sigma_deg=sigma_deg, tau_r=tau_r, beta_spec=beta_spec, beta_sg=beta_sg,
                            tau_ramp_floor=tau_ramp_floor, skirt_deg=skirt_deg)
        loss = asym_huber_censored_log_loss(pred, log_tgt, unsat, tau=tau, delta_pos=delta_pos, delta_neg=delta_neg)
        val = float(loss.detach())
        if val < best_l:
            best_l = val; best_rig = MixedRig(pos, rgb, rng, rig.is_spot, s_dir, out_d, ir_param, amb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in pgs for p in g['params']], max_norm=2.5)
        opt.step(); sched.step()
        with torch.no_grad():
            pos.clamp_(lo, hi)
            log_rgb.clamp_(math.log(LO_C), math.log(hi_c))
            if fit_range: log_rng.clamp_(math.log(LO_R), math.log(hi_r))
            if has_spot:
                s_dir.copy_(unit(s_dir))
                log_out.clamp_(math.log(LO_OUT), math.log(HI_OUT))
                ir_param.clamp_(LO_IR, HI_IR)
            if fit_global and amb is not None: amb.clamp_(0.0, 1.0)

    with torch.no_grad():
        val = float(asym_huber_censored_log_loss(
            linear_mixed(proxy, dark_base, g_amb, amb, pos, log_rgb.exp(), log_rng.exp(), rig.is_spot, s_dir,
                         log_out.exp(), ir_param, sigma_deg=sigma_deg, tau_r=tau_r, beta_spec=beta_spec,
                         beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor, skirt_deg=skirt_deg),
            log_tgt, unsat, tau=tau, delta_pos=delta_pos, delta_neg=delta_neg))
        if val < best_l:
            best_l = val; best_rig = MixedRig(pos, log_rgb.exp(), log_rng.exp(), rig.is_spot, s_dir, log_out.exp(), ir_param, amb)
    return best_rig, best_l


@torch.no_grad()
def fw_mixed_birth_oracle(base_lin, dict_pack, col_norm, log_tgt, unsat, existing_pos=None,
                          tau=0.06, delta_pos=0.25, top_m=14, min_sep=0.25):
    c_all, a_pos, a_sp, a_dir = dict_pack['c_all'], dict_pack['atom_pos'], dict_pack['atom_is_spot'], dict_pack['atom_dir']
    m3 = float(base_lin.numel())
    r = torch.log1p(base_lin.clamp_min(0.0) / tau) - log_tgt
    r_eff = torch.where(unsat, r, r.clamp_max(0.0))
    dloss_dr = (r_eff * torch.rsqrt(1.0 + (r_eff / delta_pos).square())) / m3
    dloss_dp = torch.where(unsat | (r < 0.0), dloss_dr / (base_lin.clamp_min(0.0) + tau), torch.zeros_like(r))

    neg_g = torch.empty((len(c_all), 3), dtype=torch.float32)
    for c in range(3):
        neg_g[:, c] = -(c_all[:, :, c] @ dloss_dp[:, c])
    scores = neg_g.clamp_min(0.0).norm(dim=1) / col_norm.clamp_min(1e-4)

    if existing_pos is not None and len(existing_pos) > 0:
        dmin = torch.cdist(a_pos, existing_pos).min(dim=1).values
        scores = torch.where(dmin < min_sep, torch.full_like(scores, -1e9), scores)

    n_pt = dict_pack['n_pt']
    pt_scores = torch.where(col_norm[:n_pt] > 0.03, scores[:n_pt], torch.full_like(scores[:n_pt], -1e9))
    sp_scores = torch.where(col_norm[n_pt:] > 0.03, scores[n_pt:], torch.full_like(scores[n_pt:], -1e9))
    top_pt = torch.topk(pt_scores, min(top_m // 2, n_pt)).indices.tolist()
    top_sp = (torch.topk(sp_scores, min(top_m, len(sp_scores))).indices + n_pt).tolist()

    def eval_cand_list(cands_idx):
        best_l = float('inf'); best_idx = cands_idx[0]; best_rgb = torch.tensor([0.8, 0.8, 0.8])
        best_outer = dict_pack['outer_ref']
        grid = [0.40, 1.00, 2.00, 3.50, 5.50]
        for idx in cands_idx:
            is_sp_c = bool(a_sp[idx])
            cone_trials = [(dict_pack['outer_ref'], c_all[idx])]
            if is_sp_c and 'c_pt' in dict_pack:
                sp_loc = idx - n_pt
                a_i, d_i = sp_loc // dict_pack['n_dirs'], sp_loc % dict_pack['n_dirs']
                p_orig = int(dict_pack['sp_anchor_idx'][a_i])
                sdotl_1 = -(dict_pack['om_sp'][:, a_i, :] * ICO_DIRS[d_i][None, :]).sum(dim=-1)
                for out_try in (46.0, 82.0):
                    co = math.cos(out_try * math.pi / 360.0)
                    ci = math.cos(out_try * 0.45 * math.pi / 360.0)
                    cn = ((sdotl_1 - co) / max(ci - co, 1e-4)).clamp(0.0, 1.0).square()
                    cone_trials.append((out_try, dict_pack['c_pt'][p_orig] * cn[:, None]))

            g_dir = neg_g[idx].clamp_min(0.02)
            g_dir = g_dir / g_dir.max().clamp_min(1e-6)
            for out_deg_c, col in cone_trials:
                bs = 1.0; bsl = float('inf')
                for s_try in grid:
                    l_try = float(asym_huber_censored_log_loss(base_lin + (s_try * g_dir)[None] * col, log_tgt, unsat, tau=tau, delta_pos=delta_pos))
                    if l_try < bsl: bsl = l_try; bs = s_try
                rgb_try = (bs * g_dir).clone()
                for c in range(3):
                    bv = float(rgb_try[c]); bcl = bsl
                    for mult in [0.45, 0.72, 1.35, 1.8]:
                        cand = rgb_try.clone(); cand[c] = min(max(bv * mult, LO_C), HI_C)
                        l_c = float(asym_huber_censored_log_loss(base_lin + cand[None] * col, log_tgt, unsat, tau=tau, delta_pos=delta_pos))
                        if l_c < bcl: bcl = l_c; bv = float(cand[c])
                    rgb_try[c] = bv; bsl = bcl
                if bsl < best_l:
                    best_l = bsl; best_idx = idx; best_rgb = rgb_try.clone(); best_outer = out_deg_c
        return (a_pos[best_idx], best_rgb, bool(a_sp[best_idx]), a_dir[best_idx],
                best_outer if bool(a_sp[best_idx]) else 60.0,
                0.45 if bool(a_sp[best_idx]) else 0.5, best_l)

    return eval_cand_list(top_pt), eval_cand_list(top_sp)


@torch.no_grad()
def propose_mixed_dipole_split(proxy_sub, dark_base, g_amb, rig, bounds, log_tgt, unsat,
                               sigma_deg=4.0, tau_r=0.06, tau=0.06, delta_pos=0.25, eps_probe=0.12, split_sep=0.20):
    k_n = len(rig)
    lo, hi = torch.tensor(bounds[0], dtype=torch.float32), torch.tensor(bounds[1], dtype=torch.float32)
    contrib = lamp_contributions_mixed(proxy_sub, rig.pos, rig.rgb, rig.rng, rig.is_spot,
                                       rig.spot_dir, rig.outer_deg, rig.inner_ratio, sigma_deg=sigma_deg, tau_r=tau_r)
    tot_lin = dark_base + (0 if (rig.amb_rgb is None or g_amb is None) else rig.amb_rgb[None] * g_amb) + contrib.sum(dim=1)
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

    p_pos, p_rgb, p_rng, p_sp, p_dir, p_out, p_ir, meta = [], [], [], [], [], [], [], []
    for m in range(k_n):
        if float(rig.rgb[m].max()) < 0.40: continue
        pm = rig.pos[m]
        for ax in axes:
            for sgn in (1.0, -1.0):
                p_pos.append((pm + sgn * eps_probe * ax).clamp(lo + 1e-3, hi - 1e-3))
                p_rgb.append(rig.rgb[m]); p_rng.append(rig.rng[m]); p_sp.append(rig.is_spot[m])
                p_dir.append(rig.spot_dir[m]); p_out.append(rig.outer_deg[m]); p_ir.append(rig.inner_ratio[m])
            meta.append((m, ax))
    if not meta: return None
    p_pos_t, p_rgb_t, p_rng_t = torch.stack(p_pos), torch.stack(p_rgb), torch.stack(p_rng)
    p_sp_t, p_dir_t, p_out_t, p_ir_t = torch.stack(p_sp), torch.stack(p_dir), torch.stack(p_out), torch.stack(p_ir)
    p_c = torch.cat([lamp_contributions_mixed(proxy_sub, p_pos_t[i0:i0+36], p_rgb_t[i0:i0+36], p_rng_t[i0:i0+36],
                                              p_sp_t[i0:i0+36], p_dir_t[i0:i0+36], p_out_t[i0:i0+36], p_ir_t[i0:i0+36],
                                              sigma_deg=sigma_deg, tau_r=tau_r) for i0 in range(0, len(p_pos_t), 36)], dim=1)

    best_sc = 0.0; best_m = None; best_ax = None
    for idx_c, (m, ax) in enumerate(meta):
        d2_c = 0.5 * (p_c[:, 2 * idx_c] + p_c[:, 2 * idx_c + 1]) - contrib[:, m]
        sc = float((g_lin * d2_c).sum())
        if sc < best_sc: best_sc = sc; best_m = m; best_ax = ax
    if best_m is None: return None
    cand = rig.subset([j for j in range(k_n) if j != best_m])
    pm = rig.pos[best_m]; rh = (rig.rgb[best_m] * 0.5).clamp_min(LO_C)
    p1 = (pm + split_sep * best_ax).clamp(lo + 1e-3, hi - 1e-3)
    p2 = (pm - split_sep * best_ax).clamp(lo + 1e-3, hi - 1e-3)
    cand = cand.append_one(p1, rh, rig.rng[best_m], rig.is_spot[best_m], rig.spot_dir[best_m], rig.outer_deg[best_m], rig.inner_ratio[best_m])
    cand = cand.append_one(p2, rh, rig.rng[best_m], rig.is_spot[best_m], rig.spot_dir[best_m], rig.outer_deg[best_m], rig.inner_ratio[best_m])
    return best_sc, cand


def solve_mixed_proxy(proxy_full, proxy_sub, dark_full, g_amb_full, pool_xyz, dict_s1, dict_full,
                      y_disp_full, bounds, fit_global=True, k_max=16,
                      tau_s1=0.10, tau_s2=0.06, delta_pos=0.25, eps0=1.2e-4, beta_pt=0.065, beta_sp=0.075,
                      hi_c=HI_C, hi_r=HI_R):
    t0 = time.perf_counter()
    dark_sub = dark_full[::5]
    g_amb_sub = None if (not fit_global or g_amb_full is None) else g_amb_full[::5]
    dark_mid = dark_full[::2]
    g_amb_mid = None if (not fit_global or g_amb_full is None) else g_amb_full[::2]

    lt1_full, un1_full = make_censored_target(y_disp_full, tau=tau_s1)
    lt2_full, un2_full = make_censored_target(y_disp_full, tau=tau_s2)
    lt1_sub, un1_sub = lt1_full[::5], un1_full[::5]
    lt2_sub, un2_sub = lt2_full[::5], un2_full[::5]

    bs1, bg1, af1 = proxy_sub.nyquist_gates(alpha_nyq=0.20, kappa_nyq=20.0)
    dneg_s1 = (0.03 + (delta_pos - 0.03) * af1)[:, None].expand(-1, 3)
    tr_floor_s1 = 0.12

    c_s1_base = dict_s1['c_all']
    n_atoms, n_pt = len(c_s1_base), dict_s1['n_pt']
    c_s1_use = torch.cat([c_s1_base, g_amb_sub[None]], dim=0) if fit_global else c_s1_base

    col_norm_s1 = torch.log1p(c_s1_use.clamp_min(0.0) / tau_s1).reshape(len(c_s1_use), -1).norm(dim=1).clamp_min(1e-4)
    col_scale_s1 = col_norm_s1 / math.sqrt(dark_sub.numel())
    type_mult = torch.ones(len(c_s1_use), dtype=torch.float32)
    type_mult[n_pt:n_atoms] = 1.04
    if fit_global: type_mult[-1] = 0.02

    w0 = torch.full((len(c_s1_use), 3), 0.015, dtype=torch.float32)
    if fit_global: w0[-1] = 0.05
    w0, _ = solve_mixed_group_sparse_bb(c_s1_use, dark_sub, lt1_sub, un1_sub, 2e-6 * col_scale_s1 * type_mult, w0,
                                        iters=110, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, w_max=hi_c)
    w = w0.clone()
    for _ in range(2):
        gn = w.norm(dim=1) * col_scale_s1
        lam_v = 1.0e-4 * col_scale_s1 * type_mult / (gn + 0.003)
        w, _ = solve_mixed_group_sparse_bb(c_s1_use, dark_sub, lt1_sub, un1_sub, lam_v, w,
                                           iters=80, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1, w_max=hi_c)

    amb_init = w[-1].clamp(0.0, 0.8) if fit_global else None
    w_lamps, cs_lamps = w[:n_atoms], col_scale_s1[:n_atoms]
    gn_np = (w_lamps.norm(dim=1) * cs_lamps).numpy()
    wmax_np = w_lamps.max(dim=1).values.numpy()
    act_pt = np.flatnonzero((wmax_np[:n_pt] > 0.03) & (gn_np[:n_pt] > 0.0010))
    if len(act_pt) > 15: act_pt = act_pt[np.argsort(-gn_np[act_pt])[:15]]
    act_sp = n_pt + np.flatnonzero((wmax_np[n_pt:] > 0.06) & (gn_np[n_pt:] > 0.00045))
    if len(act_sp) > 9: act_sp = act_sp[np.argsort(-gn_np[act_sp])[:9]]
    active = np.concatenate([act_pt, act_sp])
    if len(active) < 8:
        gn0 = (w0[:n_atoms].norm(dim=1) * cs_lamps).numpy()
        active = np.argsort(-gn0)[:min(14, n_atoms)]
        w_use = np.maximum(w_lamps.numpy()[active], w0[:n_atoms].numpy()[active])
    else:
        w_use = w_lamps.numpy()[active]

    act_t = torch.as_tensor(active, dtype=torch.long)
    rig = MixedRig(
        pos=dict_s1['atom_pos'][act_t],
        rgb=torch.as_tensor(np.clip(w_use, LO_C, hi_c), dtype=torch.float32),
        rng=torch.full((len(active),), 7.5 if hi_r > 16.0 else 6.5, dtype=torch.float32),
        is_spot=dict_s1['atom_is_spot'][act_t],
        spot_dir=dict_s1['atom_dir'][act_t],
        outer_deg=torch.where(dict_s1['atom_is_spot'][act_t], torch.full((len(active),), dict_s1['outer_ref']), torch.full((len(active),), 60.0)),
        inner_ratio=torch.where(dict_s1['atom_is_spot'][act_t], torch.full((len(active),), dict_s1['inner_ratio_ref']), torch.full((len(active),), 0.5)),
        amb_rgb=amb_init,
    )
    n_seed, n_seed_sp = len(rig), rig.n_spot

    cn_s1_t2 = torch.log1p(dict_s1['c_all'].clamp_min(0.0) / tau_s2).reshape(n_atoms, -1).norm(dim=1).clamp_min(1e-4)
    cn_full_t2 = torch.log1p(dict_full['c_all'].clamp_min(0.0) / tau_s2).reshape(n_atoms, -1).norm(dim=1).clamp_min(1e-4)

    rig, _ = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt1_sub, un1_sub, rig, bounds,
                         steps=42, sigma_deg=6.0, tau_r=0.15, beta_spec=bs1, beta_sg=bg1,
                         tau_ramp_floor=tr_floor_s1, skirt_deg=12.0, tau=tau_s1, delta_pos=delta_pos,
                         delta_neg=dneg_s1, fit_range=False, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)

    while len(rig) > 2:
        m_cur = len(rig)
        with torch.no_grad():
            contrib = lamp_contributions_mixed(proxy_sub, rig.pos, rig.rgb, rig.rng, rig.is_spot, rig.spot_dir,
                                               rig.outer_deg, rig.inner_ratio, sigma_deg=5.0, tau_r=0.10,
                                               beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=tr_floor_s1, skirt_deg=8.0)
            tot_lin = dark_sub + (0 if not fit_global else rig.amb_rgb[None] * g_amb_sub) + contrib.sum(dim=1)
            cur_l1 = float(asym_huber_censored_log_loss(tot_lin, lt1_sub, un1_sub, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
            cur_mdl = mdl_mixed(cur_l1, rig, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
            dmat = torch.cdist(rig.pos, rig.pos) + torch.eye(m_cur) * 1e6

            if float(dmat.min()) < 0.18:
                fi = int(dmat.argmin()); i, j = fi // m_cur, fi % m_cur
                wi, wj = float(rig.rgb[i].norm()), float(rig.rgb[j].norm())
                p_n = (wi * rig.pos[i] + wj * rig.pos[j]) / max(wi + wj, 1e-6)
                c_n = (rig.rgb[i] + rig.rgb[j]).clamp(LO_C, hi_c)
                r_n = (wi * rig.rng[i] + wj * rig.rng[j]) / max(wi + wj, 1e-6)
                both_sp = bool(rig.is_spot[i] and rig.is_spot[j] and float((rig.spot_dir[i] * rig.spot_dir[j]).sum()) > 0.30)
                d_n = unit(wi * rig.spot_dir[i] + wj * rig.spot_dir[j]) if both_sp else torch.tensor([0.0, -1.0, 0.0])
                o_n = (wi * rig.outer_deg[i] + wj * rig.outer_deg[j]) / max(wi + wj, 1e-6) if both_sp else 60.0
                ir_n = (wi * rig.inner_ratio[i] + wj * rig.inner_ratio[j]) / max(wi + wj, 1e-6) if both_sp else 0.5
                rig = rig.subset([k for k in range(m_cur) if k not in (i, j)]).append_one(p_n, c_n, r_n, both_sp, d_n, o_n, ir_n)
                continue

            best_mdl = float('inf'); best_rig = None
            for i in range(m_cur):
                l_try = float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt1_sub, un1_sub,
                                                           tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                cand = rig.subset([k for k in range(m_cur) if k != i])
                m_try = mdl_mixed(l_try, cand, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
                if m_try < best_mdl: best_mdl = m_try; best_rig = cand

            pairs = [(i, j) for i in range(m_cur) for j in range(i + 1, m_cur) if float(dmat[i, j]) < 1.35]
            if pairs:
                mp, mc, mr, msp, md, mo, mir = [], [], [], [], [], [], []
                for i, j in pairs:
                    wi, wj = float(rig.rgb[i].norm()), float(rig.rgb[j].norm())
                    mp.append((wi * rig.pos[i] + wj * rig.pos[j]) / max(wi + wj, 1e-6))
                    mc.append((rig.rgb[i] + rig.rgb[j]).clamp(LO_C, hi_c))
                    mr.append((wi * rig.rng[i] + wj * rig.rng[j]) / max(wi + wj, 1e-6))
                    sp_m = bool(rig.is_spot[i] and rig.is_spot[j] and float((rig.spot_dir[i] * rig.spot_dir[j]).sum()) > 0.30)
                    msp.append(sp_m)
                    md.append(unit(wi * rig.spot_dir[i] + wj * rig.spot_dir[j]) if sp_m else torch.tensor([0.0, -1.0, 0.0]))
                    mo.append(float((wi * rig.outer_deg[i] + wj * rig.outer_deg[j]) / max(wi + wj, 1e-6)) if sp_m else 60.0)
                    mir.append(float((wi * rig.inner_ratio[i] + wj * rig.inner_ratio[j]) / max(wi + wj, 1e-6)) if sp_m else 0.5)
                mp_t, mc_t, mr_t = torch.stack(mp), torch.stack(mc), torch.stack(mr)
                msp_t, md_t = torch.tensor(msp, dtype=torch.bool), torch.stack(md)
                mo_t, mir_t = torch.tensor(mo, dtype=torch.float32), torch.tensor(mir, dtype=torch.float32)
                m_c = lamp_contributions_mixed(proxy_sub, mp_t, mc_t, mr_t, msp_t, md_t, mo_t, mir_t,
                                               sigma_deg=5.0, tau_r=0.10, beta_spec=bs1, beta_sg=bg1,
                                               tau_ramp_floor=tr_floor_s1, skirt_deg=8.0)
                for pi, (i, j) in enumerate(pairs):
                    l_try = float(asym_huber_censored_log_loss(tot_lin - contrib[:, i] - contrib[:, j] + m_c[:, pi],
                                                               lt1_sub, un1_sub, tau=tau_s1, delta_pos=delta_pos, delta_neg=dneg_s1))
                    cand = rig.subset([k for k in range(m_cur) if k not in (i, j)]).append_one(mp_t[pi], mc_t[pi], mr_t[pi], msp[pi], md_t[pi], mo[pi], mir[pi])
                    m_try = mdl_mixed(l_try, cand, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
                    if m_try < best_mdl: best_mdl = m_try; best_rig = cand

        if m_cur <= k_max and best_mdl >= cur_mdl:
            break
        rig = best_rig
        rig, _ = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt1_sub, un1_sub, rig, bounds,
                             steps=16, sigma_deg=5.0, tau_r=0.10, beta_spec=bs1, beta_sg=bg1,
                             tau_ramp_floor=tr_floor_s1, skirt_deg=8.0, tau=tau_s1, delta_pos=delta_pos,
                             delta_neg=dneg_s1, lr_pos=0.05, lr_rgb=0.08, fit_range=False, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)

    rig, cur_l2 = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt2_sub, un2_sub, rig, bounds,
                              steps=55, sigma_deg=4.0, tau_r=0.06, skirt_deg=4.0, tau=tau_s2, delta_pos=delta_pos,
                              lr_pos=0.06, lr_rgb=0.09, lr_rng=0.07, fit_range=True, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)
    n_birth = 0; n_prune = 0; n_split = 0; n_reloc = 0; n_flip = 0

    for _sweep in range(9):
        k_cur = len(rig)
        cur_mdl = mdl_mixed(cur_l2, rig, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
        changed = False

        if k_cur > 2:
            with torch.no_grad():
                contrib = lamp_contributions_mixed(proxy_sub, rig.pos, rig.rgb, rig.rng, rig.is_spot, rig.spot_dir,
                                                   rig.outer_deg, rig.inner_ratio, sigma_deg=4.0, tau_r=0.06)
                tot_lin = dark_sub + (0 if not fit_global else rig.amb_rgb[None] * g_amb_sub) + contrib.sum(dim=1)
                loo = [float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos)) for i in range(k_cur)]
            weakest = int(np.argmin(loo))
            cand_pr = rig.subset([j for j in range(k_cur) if j != weakest])
            if mdl_mixed(loo[weakest], cand_pr, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp) < cur_mdl:
                r_pr, l_pr = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt2_sub, un2_sub, cand_pr, bounds,
                                         steps=32, sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos,
                                         lr_pos=0.04, lr_rgb=0.07, lr_rng=0.05, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)
                if mdl_mixed(l_pr, r_pr, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp) < cur_mdl:
                    rig, cur_l2 = r_pr, l_pr; n_prune += 1; changed = True; continue

        with torch.no_grad():
            contrib = lamp_contributions_mixed(proxy_sub, rig.pos, rig.rgb, rig.rng, rig.is_spot, rig.spot_dir,
                                               rig.outer_deg, rig.inner_ratio, sigma_deg=4.0, tau_r=0.06)
            tot_lin = dark_sub + (0 if not fit_global else rig.amb_rgb[None] * g_amb_sub) + contrib.sum(dim=1)
        flip_cands = []
        for i in range(k_cur):
            base_wo = tot_lin - contrib[:, i]
            if not bool(rig.is_spot[i]):
                with torch.no_grad():
                    nd = len(ICO_DIRS)
                    cs12 = lamp_contributions_mixed(proxy_sub, rig.pos[i:i+1].repeat(nd, 1),
                                                    (rig.rgb[i:i+1] * 1.45).clamp(LO_C, hi_c).repeat(nd, 1),
                                                    rig.rng[i:i+1].repeat(nd), torch.ones(nd, dtype=torch.bool),
                                                    ICO_DIRS, torch.full((nd,), 64.0), torch.full((nd,), 0.45),
                                                    sigma_deg=4.0, tau_r=0.06)
                    losses12 = [float(asym_huber_censored_log_loss(base_wo + cs12[:, d], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos)) for d in range(nd)]
                bd = int(np.argmin(losses12))
                if losses12[bd] < cur_l2 * 1.08:
                    cand = rig.clone(); cand.is_spot[i] = True; cand.spot_dir[i] = ICO_DIRS[bd]
                    cand.outer_deg[i] = 68.0; cand.inner_ratio[i] = 0.48
                    cand.rgb[i] = (rig.rgb[i] * 1.45).clamp(LO_C, hi_c)
                    flip_cands.append((losses12[bd], i, 'pt->sp', cand))
            else:
                with torch.no_grad():
                    best_pt_l = float('inf'); best_sc = 0.65
                    for sc in (0.45, 0.70, 0.95):
                        cp = lamp_contributions_mixed(proxy_sub, rig.pos[i:i+1], (rig.rgb[i:i+1] * sc).clamp(LO_C, hi_c),
                                                      rig.rng[i:i+1], torch.zeros(1, dtype=torch.bool),
                                                      rig.spot_dir[i:i+1], rig.outer_deg[i:i+1], rig.inner_ratio[i:i+1],
                                                      sigma_deg=4.0, tau_r=0.06)
                        l_pt = float(asym_huber_censored_log_loss(base_wo + cp[:, 0], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos))
                        if l_pt < best_pt_l: best_pt_l = l_pt; best_sc = sc
                if best_pt_l < cur_l2 * 1.12 or float(rig.outer_deg[i]) > 112.0:
                    cand = rig.clone(); cand.is_spot[i] = False; cand.rgb[i] = (rig.rgb[i] * best_sc).clamp(LO_C, hi_c)
                    flip_cands.append((best_pt_l, i, 'sp->pt', cand))

        best_mdl_cand = cur_mdl; best_action = None
        flip_cands.sort(key=lambda x: x[0])
        for _, _i, _tag, f_cand in flip_cands[:2]:
            rf, lf = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt2_sub, un2_sub, f_cand, bounds,
                                 steps=34, sigma_deg=4.0, tau_r=0.06, skirt_deg=2.0, tau=tau_s2, delta_pos=delta_pos,
                                 lr_pos=0.035, lr_rgb=0.07, lr_rng=0.05, lr_dir=0.09, lr_ang=0.07, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)
            fm = mdl_mixed(lf, rf, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
            if fm < best_mdl_cand - 0.004: best_mdl_cand = fm; best_action = ('flip', rf, lf)

        if k_cur < k_max:
            with torch.no_grad():
                base_cur = linear_mixed(proxy_sub, dark_sub, g_amb_sub, rig.amb_rgb, rig.pos, rig.rgb, rig.rng,
                                        rig.is_spot, rig.spot_dir, rig.outer_deg, rig.inner_ratio, sigma_deg=4.0, tau_r=0.06)
                pt1, sp1 = fw_mixed_birth_oracle(base_cur, dict_s1, cn_s1_t2, lt2_sub, un2_sub, existing_pos=rig.pos, tau=tau_s2, delta_pos=delta_pos)
                pt2, sp2 = fw_mixed_birth_oracle(base_cur, dict_full, cn_full_t2, lt2_sub, un2_sub, existing_pos=rig.pos, tau=tau_s2, delta_pos=delta_pos)
                b_pt = pt1 if pt1[-1] <= pt2[-1] else pt2
                b_sp = sp1 if sp1[-1] <= sp2[-1] else sp2
            for bp_n, bc_n, bsp_n, bdir_n, bo_n, bir_n, _ in (b_pt, b_sp):
                cand_b = rig.append_one(bp_n, bc_n, 6.5, bsp_n, bdir_n, bo_n, bir_n)
                rb, lb = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt2_sub, un2_sub, cand_b, bounds,
                                     steps=45, sigma_deg=4.0, tau_r=0.06, skirt_deg=6.0 if bsp_n else 0.0,
                                     tau=tau_s2, delta_pos=delta_pos,
                                     lr_pos=0.055, lr_rgb=0.085, lr_rng=0.06, lr_dir=0.10, lr_ang=0.08, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)
                bm = mdl_mixed(lb, rb, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
                if bm < best_mdl_cand - 0.005: best_mdl_cand = bm; best_action = ('birth', rb, lb)

            sp_prop = propose_mixed_dipole_split(proxy_sub, dark_sub, g_amb_sub, rig, bounds, lt2_sub, un2_sub,
                                                 sigma_deg=4.0, tau_r=0.06, tau=tau_s2, delta_pos=delta_pos)
            if sp_prop is not None:
                _sc, cand_s = sp_prop
                rs, ls = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt2_sub, un2_sub, cand_s, bounds,
                                     steps=42, sigma_deg=4.0, tau_r=0.06, skirt_deg=2.0, tau=tau_s2, delta_pos=delta_pos,
                                     lr_pos=0.055, lr_rgb=0.085, lr_rng=0.06, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)
                sm = mdl_mixed(ls, rs, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
                if sm < best_mdl_cand - 0.005: best_mdl_cand = sm; best_action = ('split', rs, ls)

        with torch.no_grad():
            contrib = lamp_contributions_mixed(proxy_sub, rig.pos, rig.rgb, rig.rng, rig.is_spot, rig.spot_dir,
                                               rig.outer_deg, rig.inner_ratio, sigma_deg=4.0, tau_r=0.06)
            tot_lin = dark_sub + (0 if not fit_global else rig.amb_rgb[None] * g_amb_sub) + contrib.sum(dim=1)
            loo = [float(asym_huber_censored_log_loss(tot_lin - contrib[:, i], lt2_sub, un2_sub, tau=tau_s2, delta_pos=delta_pos)) for i in range(k_cur)]
        slot = int(np.argmin(loo))
        keep_r = rig.subset([j for j in range(k_cur) if j != slot])
        with torch.no_grad():
            base_m = linear_mixed(proxy_sub, dark_sub, g_amb_sub, keep_r.amb_rgb, keep_r.pos, keep_r.rgb, keep_r.rng,
                                  keep_r.is_spot, keep_r.spot_dir, keep_r.outer_deg, keep_r.inner_ratio, sigma_deg=4.0, tau_r=0.06)
            rp1, rs1 = fw_mixed_birth_oracle(base_m, dict_s1, cn_s1_t2, lt2_sub, un2_sub, existing_pos=keep_r.pos, tau=tau_s2, delta_pos=delta_pos)
            rp2, rs2 = fw_mixed_birth_oracle(base_m, dict_full, cn_full_t2, lt2_sub, un2_sub, existing_pos=keep_r.pos, tau=tau_s2, delta_pos=delta_pos)
            r_pt = rp1 if rp1[-1] <= rp2[-1] else rp2
            r_sp = rs1 if rs1[-1] <= rs2[-1] else rs2
        for rp_n, rc_n, rsp_n, rdir_n, ro_n, rir_n, _ in (r_pt, r_sp):
            if float(torch.norm(rp_n - rig.pos[slot])) > 0.30 or (rsp_n != bool(rig.is_spot[slot])):
                cand_r = keep_r.append_one(rp_n, rc_n, 6.5, rsp_n, rdir_n, ro_n, rir_n)
                rr, lr = slide_mixed(proxy_sub, dark_sub, g_amb_sub, lt2_sub, un2_sub, cand_r, bounds,
                                     steps=42, sigma_deg=4.0, tau_r=0.06, skirt_deg=6.0 if rsp_n else 0.0,
                                     tau=tau_s2, delta_pos=delta_pos,
                                     lr_pos=0.055, lr_rgb=0.085, lr_rng=0.06, lr_dir=0.10, lr_ang=0.08, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)
                rm = mdl_mixed(lr, rr, eps0=eps0, beta_pt=beta_pt, beta_sp=beta_sp)
                if lr < cur_l2 * 0.98 and rm < best_mdl_cand:
                    best_mdl_cand = rm; best_action = ('reloc', rr, lr)

        if best_action is not None:
            kind, rig, cur_l2 = best_action
            if kind == 'birth': n_birth += 1
            elif kind == 'split': n_split += 1
            elif kind == 'flip': n_flip += 1
            else: n_reloc += 1
            changed = True
        if not changed:
            break

    proxy_mid = proxy_full.subset(stride=2)
    rig, fin_l = slide_mixed(proxy_mid, dark_mid, g_amb_mid, lt2_full[::2], un2_full[::2], rig, bounds,
                             steps=80, sigma_deg=3.0, tau_r=0.035, skirt_deg=0.0, tau=tau_s2, delta_pos=delta_pos,
                             lr_pos=0.025, lr_rgb=0.04, lr_rng=0.035, lr_dir=0.04, lr_ang=0.035, lr_amb=0.015,
                             fit_range=True, fit_global=fit_global, hi_c=hi_c, hi_r=hi_r)

    return rig, dict(
        n_seed=n_seed, n_seed_sp=n_seed_sp, k_est=len(rig), n_pt_est=rig.n_point, n_sp_est=rig.n_spot,
        n_birth=n_birth, n_prune=n_prune, n_split=n_split, n_reloc=n_reloc, n_flip=n_flip,
        amb_proxy=None if rig.amb_rgb is None else [float(v) for v in rig.amb_rgb],
        proxy_loss=fin_l, proxy_s=time.perf_counter() - t0,
    )


def tangent_basis_s2(d_vec):
    d = d_vec / max(float(np.linalg.norm(d_vec)), 1e-8)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    t1 = np.cross(d, ref); t1 /= max(float(np.linalg.norm(t1)), 1e-8)
    t2 = np.cross(d, t1); t2 /= max(float(np.linalg.norm(t2)), 1e-8)
    return t1.astype(np.float32), t2.astype(np.float32)


def proxy_jacobian_mixed(proxy_sub, g_amb_sub, rig, lin_nat_sub, fit_global=True,
                         tau=0.06, sigma_deg=3.0, tau_r=0.035, eps_p=0.015, eps_r=0.04, eps_ang=0.03):
    """Variable-DoF Proxy Jacobian for Mixed Point (7 cols) + Spot (11 cols) [+ Global Ambient (3 cols)]."""
    k_n = len(rig)
    offsets = []; col_ptr = 0
    for k in range(k_n):
        dofs = 11 if bool(rig.is_spot[k]) else 7
        offsets.append((col_ptr, dofs))
        col_ptr += dofs
    amb_off = col_ptr
    total_cols = col_ptr + (3 if fit_global else 0)
    tangents = [tangent_basis_s2(rig.spot_dir[k].numpy()) if bool(rig.is_spot[k]) else None for k in range(k_n)]

    with torch.no_grad():
        contrib = lamp_contributions_mixed(proxy_sub, rig.pos, rig.rgb, rig.rng, rig.is_spot,
                                           rig.spot_dir, rig.outer_deg, rig.inner_ratio,
                                           sigma_deg=sigma_deg, tau_r=tau_r, skirt_deg=0.0)
        inv_denom = 1.0 / (lin_nat_sub.clamp_min(0.0) + tau)
        j_mat = torch.zeros((lin_nat_sub.numel(), total_cols), dtype=torch.float32)

        for k in range(k_n):
            c0, dofs = offsets[k]
            is_sp = bool(rig.is_spot[k])
            for c in range(3):
                col_img = torch.zeros_like(lin_nat_sub)
                col_img[:, c] = contrib[:, k, c] * inv_denom[:, c]
                j_mat[:, c0 + 3 + c] = col_img.reshape(-1)

            n_pr = 16 if is_sp else 8
            p_pr = rig.pos[k:k+1].repeat(n_pr, 1)
            c_pr = rig.rgb[k:k+1].repeat(n_pr, 1)
            r_pr = rig.rng[k:k+1].repeat(n_pr)
            sp_pr = rig.is_spot[k:k+1].repeat(n_pr)
            d_pr = rig.spot_dir[k:k+1].repeat(n_pr, 1)
            o_pr = rig.outer_deg[k:k+1].repeat(n_pr)
            ir_pr = rig.inner_ratio[k:k+1].repeat(n_pr)

            for ax in range(3):
                p_pr[2 * ax, ax] += eps_p; p_pr[2 * ax + 1, ax] -= eps_p
            r_pr[6] = rig.rng[k] * math.exp(eps_r); r_pr[7] = rig.rng[k] * math.exp(-eps_r)

            if is_sp:
                t1, t2 = tangents[k]
                t1_t, t2_t = torch.from_numpy(t1), torch.from_numpy(t2)
                d_pr[8] = unit(rig.spot_dir[k] + eps_ang * t1_t); d_pr[9] = unit(rig.spot_dir[k] - eps_ang * t1_t)
                d_pr[10] = unit(rig.spot_dir[k] + eps_ang * t2_t); d_pr[11] = unit(rig.spot_dir[k] - eps_ang * t2_t)
                o_pr[12] = (rig.outer_deg[k] * math.exp(eps_r)).clamp(LO_OUT, HI_OUT)
                o_pr[13] = (rig.outer_deg[k] * math.exp(-eps_r)).clamp(LO_OUT, HI_OUT)
                ir_pr[14] = (rig.inner_ratio[k] + eps_ang).clamp(LO_IR, HI_IR)
                ir_pr[15] = (rig.inner_ratio[k] - eps_ang).clamp(LO_IR, HI_IR)

            res_pr = lamp_contributions_mixed(proxy_sub, p_pr, c_pr, r_pr, sp_pr, d_pr, o_pr, ir_pr,
                                              sigma_deg=sigma_deg, tau_r=tau_r, skirt_deg=0.0)
            for ax in range(3):
                j_mat[:, c0 + ax] = (((res_pr[:, 2 * ax] - res_pr[:, 2 * ax + 1]) / (2.0 * eps_p)) * inv_denom).reshape(-1)
            j_mat[:, c0 + 6] = (((res_pr[:, 6] - res_pr[:, 7]) / (2.0 * eps_r)) * inv_denom).reshape(-1)
            if is_sp:
                j_mat[:, c0 + 7] = (((res_pr[:, 8] - res_pr[:, 9]) / (2.0 * eps_ang)) * inv_denom).reshape(-1)
                j_mat[:, c0 + 8] = (((res_pr[:, 10] - res_pr[:, 11]) / (2.0 * eps_ang)) * inv_denom).reshape(-1)
                j_mat[:, c0 + 9] = (((res_pr[:, 12] - res_pr[:, 13]) / (2.0 * eps_r)) * inv_denom).reshape(-1)
                j_mat[:, c0 + 10] = (((res_pr[:, 14] - res_pr[:, 15]) / (2.0 * eps_ang)) * inv_denom).reshape(-1)

        if fit_global and g_amb_sub is not None:
            for c in range(3):
                col_img = torch.zeros_like(lin_nat_sub)
                col_img[:, c] = g_amb_sub[:, c] * inv_denom[:, c]
                j_mat[:, amb_off + c] = col_img.reshape(-1)

    return j_mat, offsets, tangents, amb_off


def run_e44_native_gn(name, mat_c, pf, g_amb_full, init_rig, disp_target, gt_ambient,
                      work_dir=E44_WORK, fit_global=True, max_iters=22, tau=0.06, delta=0.25):
    ps = pf.subset(stride=2)
    g_amb_sub = None if (not fit_global or g_amb_full is None) else g_amb_full[::2]
    lo = np.array(PROFILES_BOUNDS['alchemist'][0], dtype=np.float32)
    hi = np.array(PROFILES_BOUNDS['alchemist'][1], dtype=np.float32)
    samples = np.concatenate([pf.ids_list[i] + i * N_PIX for i in range(3)]).tolist()
    ch_count = len(samples) * 3
    header_bytes = 2048
    k_n = len(init_rig)

    work = Path(work_dir) / 'defect_work' / f'{name}-{"fg1" if fit_global else "fg0"}-{int(time.time())}'
    work.mkdir(parents=True, exist_ok=True)
    ack = work / 'alchemist' / 'live' / 'eval.bin'
    status = []

    def launch():
        try:
            t = host.cfg('alchemist', 'live', mat_c, T, x_samples=samples, x_has_ambient=True,
                         x_ambient={'x': float(gt_ambient[0]), 'y': float(gt_ambient[1]), 'z': float(gt_ambient[2])})
            t['k'] = max(k_n, 16)
            host.jobs(work, 'alchemist', 'e44eval', [t])
        except BaseException as e:
            status.append(e)

    lt_full, un_full = make_censored_target(disp_target, tau=tau)
    lt_flat, un_flat = lt_full.reshape(-1), un_full.reshape(-1)
    lt_sub, un_sub = lt_full[::2].reshape(-1), un_full[::2].reshape(-1)

    rig = init_rig.clone()
    rig.pos.clamp_(torch.from_numpy(lo + 1e-4), torch.from_numpy(hi - 1e-4))
    t_start = time.perf_counter()

    with staged(P, e44_overlay()):
        th = threading.Thread(target=launch); th.start()
        t0 = time.monotonic()
        while not (ack.exists() and ack.stat().st_size >= header_bytes + ch_count * 4):
            if not th.is_alive() or time.monotonic() - t0 > 180:
                raise RuntimeError(f'E44MixedEval startup failed: {status}')
            time.sleep(0.01)
        time.sleep(0.25)
        try:
            with ack.open('r+b') as f, mmap.mmap(f.fileno(), header_bytes + ch_count * 4) as ch:
                while ch[0] != 1:
                    if not th.is_alive(): raise RuntimeError(f'E44MixedEval exited early: {status}')
                    time.sleep(0.001)

                def eval_native(r_obj):
                    kk = len(r_obj)
                    ch[8:12] = struct.pack('<i', kk)
                    if fit_global and r_obj.amb_rgb is not None:
                        ch[12:16] = struct.pack('<i', 1)
                        ch[16:28] = struct.pack('<fff', float(r_obj.amb_rgb[0]), float(r_obj.amb_rgb[1]), float(r_obj.amb_rgb[2]))
                    else:
                        ch[12:16] = struct.pack('<i', 0)
                    rows_np = np.zeros((kk, 13), dtype='<f4')
                    rows_np[:, 0:3] = r_obj.pos.numpy(); rows_np[:, 3:6] = r_obj.rgb.numpy()
                    rows_np[:, 6] = r_obj.rng.numpy(); rows_np[:, 7:10] = r_obj.spot_dir.numpy()
                    rows_np[:, 10] = r_obj.outer_deg.numpy(); rows_np[:, 11] = (r_obj.outer_deg * r_obj.inner_ratio).numpy()
                    rows_np[:, 12] = r_obj.is_spot.float().numpy()
                    ch[32:32 + kk * 52] = rows_np.tobytes()
                    ch[0:4] = struct.pack('<i', 2)
                    while ch[0] != 1:
                        if not th.is_alive(): raise RuntimeError(f'E44MixedEval exited during query: {status}')
                        time.sleep(0.0005)
                    mask = struct.unpack('<i', ch[4:8])[0]
                    if mask != ((1 << kk) - 1): return False, None, mask
                    raw = np.frombuffer(ch[header_bytes:header_bytes + ch_count * 4], dtype='<f4').copy()
                    return True, torch.from_numpy(raw).reshape(30000, 3), mask

                ok, lin0, mask0 = eval_native(rig)
                n_proj = 0
                if not ok:
                    gen = np.random.default_rng(7)
                    for bi in range(k_n):
                        if mask0 & (1 << bi): continue
                        orig = rig.pos[bi].numpy().copy()
                        for rad in [0.05, 0.12, 0.22, 0.35, 0.55]:
                            found = False
                            for _ in range(16):
                                dv = gen.normal(size=3).astype(np.float32); dv /= max(np.linalg.norm(dv), 1e-8)
                                rig.pos[bi] = torch.from_numpy(np.clip(orig + rad * dv, lo + 1e-4, hi - 1e-4))
                                ok, lin0, mask0 = eval_native(rig)
                                if mask0 & (1 << bi): n_proj += 1; found = True; break
                            if found: break
                    ok, lin0, mask0 = eval_native(rig)
                assert ok, f'Illegal initial E44 rig for {name}: mask={mask0}'

                cur_loss, _, _ = huber_eval(lin0.reshape(-1), lt_flat, un_flat, tau=tau, delta=delta)
                init_loss = cur_loss; lin_cur = lin0; lam = 0.08; n_evals = 1; n_acc = 0

                for _it in range(max_iters):
                    _, r_sub, w_sub = huber_eval(lin_cur[::2].reshape(-1), lt_sub, un_sub, tau=tau, delta=delta)
                    sw = w_sub * (un_sub | (r_sub < 0.0)).float()
                    eps_p = 0.018 if cur_loss > 4e-4 else 0.008
                    j_mat, offsets, tangents, amb_off = proxy_jacobian_mixed(ps, g_amb_sub, rig, lin_cur[::2], fit_global=fit_global, tau=tau, eps_p=eps_p)
                    jw = j_mat * sw[:, None]
                    h_mat = (jw.T @ j_mat).double().numpy(); g_vec = (jw.T @ r_sub).double().numpy()
                    diag_h = np.maximum(np.diag(h_mat), 1e-6); n_cols = h_mat.shape[0]

                    accepted = False
                    for _try in range(7):
                        h_damp = h_mat + lam * np.diag(diag_h) + 1e-4 * np.eye(n_cols)
                        try: step = -np.linalg.solve(h_damp, g_vec)
                        except np.linalg.LinAlgError: lam *= 5.0; continue
                        r_try = rig.clone()
                        for k in range(k_n):
                            c0, dofs = offsets[k]
                            dp = step[c0:c0+3].astype(np.float32)
                            pn = float(np.linalg.norm(dp))
                            if pn > 0.16: dp *= 0.16 / pn
                            r_try.pos[k] = torch.from_numpy(np.clip(rig.pos[k].numpy() + dp, lo + 1e-4, hi - 1e-4))
                            r_try.rgb[k] = (rig.rgb[k] * torch.from_numpy(np.exp(np.clip(step[c0+3:c0+6], -0.30, 0.30).astype(np.float32)))).clamp(LO_C, HI_C)
                            r_try.rng[k] = float(np.clip(float(rig.rng[k]) * math.exp(float(np.clip(step[c0+6], -0.25, 0.25))), LO_R, HI_R))
                            if dofs == 11:
                                t1, t2 = tangents[k]
                                d_new = rig.spot_dir[k].numpy() + float(np.clip(step[c0+7], -0.22, 0.22)) * t1 + float(np.clip(step[c0+8], -0.22, 0.22)) * t2
                                d_new /= max(float(np.linalg.norm(d_new)), 1e-8)
                                r_try.spot_dir[k] = torch.from_numpy(d_new.astype(np.float32))
                                r_try.outer_deg[k] = float(np.clip(float(rig.outer_deg[k]) * math.exp(float(np.clip(step[c0+9], -0.22, 0.22))), LO_OUT, HI_OUT))
                                r_try.inner_ratio[k] = float(np.clip(float(rig.inner_ratio[k]) + float(np.clip(step[c0+10], -0.15, 0.15)), LO_IR, HI_IR))
                        if fit_global and r_try.amb_rgb is not None:
                            r_try.amb_rgb = (rig.amb_rgb + torch.from_numpy(np.clip(step[amb_off:amb_off+3], -0.05, 0.05).astype(np.float32))).clamp(0.0, 1.0)

                        ok_t, lin_t, _ = eval_native(r_try); n_evals += 1
                        if ok_t:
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

    return rig, dict(
        init_nat_loss=init_loss, final_nat_loss=cur_loss, nat_evals=n_evals, accepted=n_acc, projected=n_proj,
        amb_final=None if rig.amb_rgb is None else [float(v) for v in rig.amb_rgb],
        defect_s=time.perf_counter() - t_start,
    )


def main(work_dir=E44_WORK, cache_dir=PROXY_CACHE_DIR, e43_dir=E43_WORK):
    os.chdir(ROOT)
    work_dir = Path(work_dir)
    benchmarks = json.loads((work_dir / 'benchmarks.json').read_text(encoding='utf-8'))
    pool_xyz = read_pool('alchemist')
    bounds = PROFILES_BOUNDS['alchemist']
    runs = [
        ('k8-A-known-global',    'alchemist-mixed-spot-k8-A',      False),
        ('k8-A-unknown-global',  'alchemist-mixed-spot-k8-A',      True),
        ('k10-S-unknown-global', 'alchemist-mixed-stylized-k10-S', True),
    ]
    cache_proxies, results = {}, {}
    for tag, bname, fg in runs:
        cfg = benchmarks[bname]; mat_c = cfg['mat']
        if mat_c not in cache_proxies:
            cdir = e43_dir if mat_c == 'S' else cache_dir
            pf = MultiViewMatFreeProxy('alchemist', mat_c, cache_dir=cdir)
            ps = pf.subset(stride=5); bs1, bg1, _ = ps.nyquist_gates()
            d_s1 = build_mixed_dictionary(ps, pool_xyz, range_ref=6.5, sigma_deg=4.5, tau_r=0.08, beta_spec=bs1, beta_sg=bg1, tau_ramp_floor=0.12)
            d_full = build_mixed_dictionary(ps, pool_xyz, range_ref=6.5, sigma_deg=4.0, tau_r=0.06)
            amb_pack = torch.load(work_dir / f'amb-basis-alchemist-{mat_c}.pt', weights_only=False)
            cache_proxies[mat_c] = (pf, ps, d_s1, d_full, amb_pack)
        pf, ps, d_s1, d_full, amb_pack = cache_proxies[mat_c]
        dark_full = amb_pack['dark_zero'] if fg else amb_pack['dark_gt_amb']
        g_amb_full = amb_pack['g_amb'] if fg else None
        y_full = np.fromfile(work_dir / f'{bname}-disp3.rgb', '<f4').reshape(3, N_PIX, 3)
        y_disp = np.concatenate([y_full[i, pf.ids_list[i]] for i in range(3)], axis=0)

        rig_proxy, pinfo = solve_mixed_proxy(pf, ps, dark_full, g_amb_full, pool_xyz, d_s1, d_full, y_disp, bounds, fit_global=fg)
        rig_final, ginfo = run_e44_native_gn(tag, mat_c, pf, g_amb_full, rig_proxy, y_disp, cfg['ambient'], work_dir=work_dir, fit_global=fg)

        use_amb = rig_final.amb_rgb.tolist() if (fg and rig_final.amb_rgb is not None) else cfg['ambient']
        eval_root = work_dir / 'est_renders'
        with staged(P, e44_overlay()):
            x_rig = make_mixed_x_rig(rig_final.to_list())
            t = host.cfg('alchemist', tag, mat_c, T + H, x_rig=x_rig, x_edits=False, x_has_ambient=True,
                         x_ambient={'x': float(use_amb[0]), 'y': float(use_amb[1]), 'z': float(use_amb[2])})
            t['k'] = len(x_rig)
            host.jobs(eval_root, f'est-{tag}', 'x-render', [t])

        f_est = frame(eval_root / f'est-{tag}' / tag, 'full')
        f_gt = frame(work_dir / 'gt_renders' / f'gt-{bname}' / bname, 'full')
        results[tag] = dict(
            bench=bname, mat=mat_c, fit_global=fg, k_gt=len(cfg['lights']),
            V0_raw=raw_rel(f_est[0], f_gt[0]), V3_raw=raw_rel(f_est[-2], f_gt[-2]), V4_raw=raw_rel(f_est[-1], f_gt[-1]),
            amb_est=use_amb, amb_gt=cfg['ambient'],
            amb_mae=float(np.mean(np.abs(np.asarray(use_amb) - np.asarray(cfg['ambient'])))),
            lights=rig_final.to_list(), **pinfo, **ginfo,
        )
    (work_dir / 'e44_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
