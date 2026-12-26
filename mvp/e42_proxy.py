"""E42-O Material-Free Zero-Ringing Reflectance Proxy & Bidirectional Smooth Visibility.

Replaces AutoLight's ringing cubic spherical RBF spline with a strictly non-negative,
zero-ringing Material-Free reflectance basis fitted purely from black-box directional probes
(basis.f32) — supporting PBR matte (A), 2-deg glossy mirrors (C), and hard-step Stylized Toon+Rim:

  R_i(omega) = w_{i,0} * mu
             + sum_{b=1}^{8} w_{i,b} * phi_b(mu; t_{i,b}, tau_{i})   [1D learnable-knot non-negative ramp]
             + mu * c_{s,i} * K_GGX(n.h, l.h; alpha_i)               [mirror-centered specular lobe]
             + mu * c_{g,i} * exp(kappa_i * (omega.u_{g,i} - 1))     [free directional SG residual lobe]

Paired with Bidirectional Smooth Visibility (smooth angular Gaussian + smooth radial sigmoid
over Embree depth cubemaps), restoring nonzero dV/dd across occluders for collider-free convergence.
"""
from pathlib import Path
import math
import numpy as np
from scipy.spatial import cKDTree
import torch

from e38_autolight_proxy import attenuation, basis, cube_directions, unit
from e40_base import ROOT, W as W40

W39 = ROOT / 'tmp/e39-o'
VIEWS = [0, 5, 6]
N_PIX = 448 * 256
LO_I, HI_I = 0.055, 9.0

PROFILES_BOUNDS = {
    'inside':    ((-4.8, 0.20,  4.2), ( 4.8, 3.0, 11.8)),
    'museum':    (( 3.82, 1.0, -0.2), (10.4, 5.4,  8.45)),
    'alchemist': (( 1.4, 1.04,  1.6), ( 8.3, 2.96, 5.95)),
}

RAMP_KNOTS = torch.tensor([0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.84, 0.94], dtype=torch.float32)
N_RAMP = 8


def urp_ggx_kernel(ndoth, ldoth, alpha):
    """URP Minimalist Cook-Torrance GGX specular kernel."""
    a2 = alpha * alpha
    d = ndoth * ndoth * (a2 - 1.0) + 1.0
    lh2 = ldoth.clamp_min(0.1).square()
    return a2 / (d * d * lh2 * (4.0 * alpha + 2.0)).clamp_min(1e-12)


def solve_2x2_nnls_ridge(g0, g1, y, reg1=0.02):
    """Closed-form energy-conserving 2-component non-negative least squares."""
    a00 = (g0 * g0).sum(dim=1, keepdim=True).clamp_min(1e-12)
    a11 = (g1 * g1).sum(dim=1, keepdim=True) + reg1
    a01 = (g0 * g1).sum(dim=1, keepdim=True)
    b0 = (g0[..., None] * y).sum(dim=1)
    b1 = (g1[..., None] * y).sum(dim=1)
    det = (a00 * a11 - a01 * a01).clamp_min(1e-12)
    u0 = (a11 * b0 - a01 * b1) / det
    u1 = (a00 * b1 - a01 * b0) / det
    c0_only = (b0 / a00).clamp_min(0.0)
    c1_only = (b1 / a11).clamp_min(0.0)
    both_ok = (u0 >= 0.0) & (u1 >= 0.0)
    use_0 = (-c0_only * b0) <= (-c1_only * b1)
    c0 = torch.where(both_ok, u0, torch.where(use_0, c0_only, torch.zeros_like(u0)))
    c1 = torch.where(both_ok, u1, torch.where(use_0, torch.zeros_like(u1), c1_only))
    c0 = c0.clamp(0.0, 1.1)
    c1 = c1.clamp(0.0, 1.0)
    tot = (c0 + c1).clamp_min(1e-12)
    scale = torch.where(tot > 1.1, 1.1 / tot, torch.ones_like(tot))
    return c0 * scale, c1 * scale


def ramp_basis(mu, tau_ramp, knots=None):
    """Evaluate 8 strictly non-negative, zero-at-mu=0 soft-step ramp basis functions of mu in [0, 1]."""
    k = RAMP_KNOTS.to(mu.device, mu.dtype) if knots is None else knots[:, None, :]
    t = tau_ramp[..., None] if torch.is_tensor(tau_ramp) else tau_ramp
    s = torch.sigmoid((mu[..., None] - k) / t)
    s0 = torch.sigmoid((-k) / t)
    s1 = torch.sigmoid((1.0 - k) / t)
    out = ((s - s0) / (s1 - s0).clamp_min(1e-4)).clamp_min(0.0)
    gate = (mu / 0.02).clamp(0.0, 1.0)[..., None]
    return out * gate


def eval_matfree_brdf(om, wo, ns, w_lin, w_ramp, tau_r, cs, alp, cg, ug, kap,
                      knots=None, beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
    """Evaluate Material-Free zero-ringing BRDF (strictly >= 0 everywhere)."""
    nl = (ns[:, None, :] * om).sum(-1).clamp_min(0.0)
    tr_eff = tau_r.clamp_min(tau_ramp_floor) if tau_ramp_floor > 0.0 else tau_r
    phi = ramp_basis(nl, tr_eff[:, None], knots=knots)
    diff_term = nl[..., None] * w_lin[:, None, :] + torch.einsum('nkb,nbc->nkc', phi, w_ramp)

    if beta_spec is not None and float(beta_spec.max()) == 0.0:
        spec_term = 0.0
    else:
        h = unit(om + wo[:, None, :])
        nh = (ns[:, None, :] * h).sum(-1).clamp(0.0, 1.0)
        lh = (om * h).sum(-1).clamp(0.0, 1.0)
        ggx = urp_ggx_kernel(nh, lh, alp[:, None])
        if beta_spec is not None:
            ggx = ggx * beta_spec[:, None]
        spec_term = (nl * ggx)[..., None] * cs[:, None, :]

    if beta_sg is not None and float(beta_sg.max()) == 0.0:
        sg_term = 0.0
    else:
        udot = (ug[:, None, :] * om).sum(-1).clamp(-1.0, 1.0)
        sg = torch.exp((kap[:, None] * (udot - 1.0)).clamp(-30.0, 0.0))
        if beta_sg is not None:
            sg = sg * beta_sg[:, None]
        sg_term = (nl * sg)[..., None] * cg[:, None, :]

    return diff_term + spec_term + sg_term


def fit_pbr_stage1(omega_b, vals_b, ng, wo, refine_steps=30, chunk=2500):
    """Stage-1 per-pixel energy-conserving Lambert+GGX fit in log-HDR space."""
    n_pts = len(vals_b)
    alphas = np.geomspace(0.010, 0.90, 20).astype(np.float32)
    ns_out = torch.empty_like(ng)
    cd_out = torch.empty((n_pts, 3), dtype=torch.float32)
    cs_out = torch.empty((n_pts, 3), dtype=torch.float32)
    alp_out = torch.empty((n_pts,), dtype=torch.float32)
    tau = 0.05

    for s0 in range(0, n_pts, chunk):
        s1 = min(n_pts, s0 + chunk)
        om = omega_b[s0:s1]
        y = vals_b[s0:s1]
        n0 = unit(ng[s0:s1])
        v = wo[s0:s1]
        m = s1 - s0

        h = unit(om + v[:, None, :])
        lh = (om * h).sum(-1).clamp(0.0, 1.0)
        y_log = torch.log1p(y / tau)
        nl0 = (n0[:, None, :] * om).sum(-1).clamp_min(0.0)
        nh0 = (n0[:, None, :] * h).sum(-1).clamp(0.0, 1.0)
        w_sqrt = (1.0 / (1.0 + y.mean(-1) / 0.5)).sqrt()
        g0w = nl0 * w_sqrt
        yw = y * w_sqrt[..., None]

        best_loss = torch.full((m,), float('inf'))
        best_cd = torch.zeros((m, 3))
        best_cs = torch.zeros((m, 3))
        best_alp = torch.full((m,), 0.25)

        for a in alphas:
            g1 = nl0 * urp_ggx_kernel(nh0, lh, float(a))
            c0, c1 = solve_2x2_nnls_ridge(g0w, g1 * w_sqrt, yw, reg1=0.02)
            pred = nl0[..., None] * c0[:, None, :] + g1[..., None] * c1[:, None, :]
            loss = (torch.log1p(pred / tau) - y_log).square().mean(dim=(1, 2)) + 1e-4 * (c1.square().mean(-1) / (float(a) + 0.05))
            better = loss < best_loss
            best_loss = torch.where(better, loss, best_loss)
            best_cd = torch.where(better[:, None], c0, best_cd)
            best_cs = torch.where(better[:, None], c1, best_cs)
            best_alp = torch.where(better, torch.full_like(best_alp, float(a)), best_alp)

        n_p = n0.clone().requires_grad_(True)
        cd_p = best_cd.clamp_min(1e-4).log().clone().requires_grad_(True)
        cs_p = best_cs.clamp_min(1e-4).log().clone().requires_grad_(True)
        la_p = best_alp.log().clone().requires_grad_(True)
        opt = torch.optim.Adam([
            {'params': [n_p], 'lr': 0.035},
            {'params': [cd_p, cs_p], 'lr': 0.07},
            {'params': [la_p], 'lr': 0.07},
        ])
        for _ in range(refine_steps):
            opt.zero_grad()
            n_cur = unit(n_p)
            cd_cur = cd_p.exp().clamp(0.0, 1.1)
            cs_cur = cs_p.exp().clamp(0.0, 1.0)
            tot = (cd_cur + cs_cur).clamp_min(1e-12)
            sc = torch.where(tot > 1.1, 1.1 / tot, torch.ones_like(tot))
            cd_cur = cd_cur * sc
            cs_cur = cs_cur * sc
            alp_cur = la_p.exp().clamp(0.010, 1.0)
            nl = (n_cur[:, None, :] * om).sum(-1).clamp_min(0.0)
            nh = (n_cur[:, None, :] * h).sum(-1).clamp(0.0, 1.0)
            pred = nl[..., None] * (cd_cur[:, None, :] + urp_ggx_kernel(nh, lh, alp_cur[:, None])[..., None] * cs_cur[:, None, :])
            loss = ((torch.log1p(pred / tau) - y_log).square().mean()
                    + 1e-4 * (cs_cur.square().mean(-1) / (alp_cur + 0.05)).mean()
                    + 1e-4 * (1.0 - (n_cur * n0).sum(-1)).mean())
            loss.backward()
            opt.step()
            with torch.no_grad():
                n_p.copy_(unit(n_p))
                bad = (n_p * n0).sum(-1) < 0.5
                if bad.any():
                    n_p[bad] = unit(0.5 * n_p[bad] + 0.5 * n0[bad])
                cd_p.clamp_(math.log(1e-5), math.log(1.1))
                cs_p.clamp_(math.log(1e-5), math.log(1.0))
                la_p.clamp_(math.log(0.010), math.log(1.0))

        with torch.no_grad():
            n_fin = unit(n_p)
            cd_fin = torch.where(cd_p.exp() < 2e-5, torch.zeros_like(cd_p), cd_p.exp().clamp(0.0, 1.1))
            cs_fin = torch.where(cs_p.exp() < 2e-5, torch.zeros_like(cs_p), cs_p.exp().clamp(0.0, 1.0))
            tot = (cd_fin + cs_fin).clamp_min(1e-12)
            sc = torch.where(tot > 1.1, 1.1 / tot, torch.ones_like(tot))
            cd_fin = cd_fin * sc
            cs_fin = cs_fin * sc
            alp_fin = la_p.exp().clamp(0.010, 1.0)
            nl_f = (n_fin[:, None, :] * om).sum(-1).clamp_min(0.0)
            nh_f = (n_fin[:, None, :] * h).sum(-1).clamp(0.0, 1.0)
            pred_f = nl_f[..., None] * (cd_fin[:, None, :] + urp_ggx_kernel(nh_f, lh, alp_fin[:, None])[..., None] * cs_fin[:, None, :])
            loss_f = (torch.log1p(pred_f / tau) - y_log).square().mean(dim=(1, 2)) + 1e-4 * (cs_fin.square().mean(-1) / (alp_fin + 0.05))
            keep_f = loss_f < best_loss
            ns_out[s0:s1] = torch.where(keep_f[:, None], n_fin, n0)
            cd_out[s0:s1] = torch.where(keep_f[:, None], cd_fin, best_cd)
            cs_out[s0:s1] = torch.where(keep_f[:, None], cs_fin, best_cs)
            alp_out[s0:s1] = torch.where(keep_f, alp_fin, best_alp)

    return ns_out, cd_out, cs_out, alp_out


def fit_per_pixel_matfree(omega_b, vals_b, ng, wo, refine_steps=35, chunk=2500):
    """Two-stage Occam's-Razor Material-Free fitting purely from black-box probes.

    Stage 1: Energy-conserving Lambert+GGX fit (guarantees crisp PBR accuracy with zero overfitting).
    Stage 2: Automatically activates on genuine non-PBR pixels whose 80%-trimmed Stage-1 log-MSE
             exceeds 0.003 (e.g. Stylized Toon bands, Fresnel Rim, Wrap/Velvet, Anisotropic) while
             excluding isolated 2-deg PBR mirror spikes, fitting learnable-knot non-negative 1D ramps
             + free directional SG lobe and accepting strictly when error drops by > 15%.
    """
    n_pts, q_dirs, _ = vals_b.shape
    tau_log = 0.05

    ns_out, wlin_out, cs_out, alp_out = fit_pbr_stage1(omega_b, vals_b, ng, wo, refine_steps=refine_steps, chunk=chunk)
    wramp_out = torch.zeros((n_pts, N_RAMP, 3), dtype=torch.float32)
    knots_out = RAMP_KNOTS[None, :].expand(n_pts, -1).clone()
    taur_out = torch.full((n_pts,), 0.04, dtype=torch.float32)
    cg_out = torch.zeros((n_pts, 3), dtype=torch.float32)
    ug_out = unit(ng).clone()
    kap_out = torch.full((n_pts,), 12.0, dtype=torch.float32)

    for s0 in range(0, n_pts, chunk):
        s1 = min(n_pts, s0 + chunk)
        om = omega_b[s0:s1]
        y = vals_b[s0:s1]
        n0 = unit(ng[s0:s1])
        v = wo[s0:s1]
        ns1, cd1, cs1, alp1 = ns_out[s0:s1], wlin_out[s0:s1], cs_out[s0:s1], alp_out[s0:s1]

        with torch.no_grad():
            h = unit(om + v[:, None, :])
            lh = (om * h).sum(-1).clamp(0.0, 1.0)
            y_log = torch.log1p(y / tau_log)
            nl1 = (ns1[:, None, :] * om).sum(-1).clamp_min(0.0)
            nh1 = (ns1[:, None, :] * h).sum(-1).clamp(0.0, 1.0)
            pred1 = nl1[..., None] * (cd1[:, None, :] + urp_ggx_kernel(nh1, lh, alp1[:, None])[..., None] * cs1[:, None, :])
            per_dir_err1 = (torch.log1p(pred1 / tau_log) - y_log).square().mean(dim=-1)
            err1 = per_dir_err1.mean(dim=1)
            k_trim = max(1, int(0.80 * q_dirs))
            err1_trim = per_dir_err1.topk(k_trim, dim=1, largest=False).values.mean(dim=1)

        non_pbr = torch.nonzero(err1_trim > 0.003, as_tuple=False).squeeze(-1)
        if len(non_pbr) == 0:
            continue

        om_s, y_s, ylog_s = om[non_pbr], y[non_pbr], y_log[non_pbr]
        n_s0, v_s = n0[non_pbr], v[non_pbr]
        ms = len(non_pbr)

        with torch.no_grad():
            nl_s0 = (n_s0[:, None, :] * om_s).sum(-1).clamp_min(0.0)
            phi0 = ramp_basis(nl_s0, 0.035)
            b_mat = torch.cat([nl_s0[..., None], phi0], dim=-1)
            btb = torch.einsum('mqb,mqc->mbc', b_mat, b_mat) + 0.05 * torch.eye(N_RAMP + 1)[None]
            bty = torch.einsum('mqb,mqc->mbc', b_mat, y_s)
            w_init = torch.linalg.solve(btb, bty).clamp(1e-4, 1.2)
            pred_ramp0 = torch.einsum('mqb,mbc->mqc', b_mat, w_init)
            res_s = (y_s - pred_ramp0).clamp_min(0.0)
            pk_idx = res_s.mean(-1).argmax(dim=1)
            ug_init = om_s[torch.arange(ms), pk_idx]
            pk_val = res_s[torch.arange(ms), pk_idx]
            y_max_s = y_s.amax(dim=(1, 2)).clamp_min(0.1)
            need_spec = pk_val.mean(-1) > 0.15 * y_max_s
            cs_s0 = torch.where(need_spec[:, None], cs1[non_pbr].clamp_min(1e-4), torch.full((ms, 3), 1e-5))
            cg_s0 = torch.where(need_spec[:, None], (pk_val * 0.25).clamp(1e-5, 1.0), torch.full((ms, 3), 1e-5))

        np_s = n_s0.clone().requires_grad_(True)
        wlin_s = w_init[:, 0].log().clone().requires_grad_(True)
        wramp_s = w_init[:, 1:].log().clone().requires_grad_(True)
        knots_s = RAMP_KNOTS[None, :].expand(ms, -1).clone().requires_grad_(True)
        taur_s = torch.full((ms,), math.log(0.025), dtype=torch.float32, requires_grad=True)
        cs_s = cs_s0.log().clone().requires_grad_(True)
        alp_s = alp1[non_pbr].clamp(0.014, 0.90).log().clone().requires_grad_(True)
        cg_s = cg_s0.log().clone().requires_grad_(True)
        ug_s = ug_init.clone().requires_grad_(True)
        kap_s = torch.full((ms,), math.log(12.0), dtype=torch.float32, requires_grad=True)

        opt2 = torch.optim.Adam([
            {'params': [np_s, ug_s], 'lr': 0.035},
            {'params': [wlin_s, wramp_s, taur_s], 'lr': 0.10},
            {'params': [knots_s], 'lr': 0.025},
            {'params': [cs_s, alp_s, cg_s, kap_s], 'lr': 0.07},
        ])
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=70, eta_min=0.005)

        for _ in range(70):
            opt2.zero_grad()
            ns = unit(np_s)
            ug = unit(ug_s)
            wl = wlin_s.exp().clamp_max(1.2)
            wr = wramp_s.exp().clamp_max(1.2)
            kn = knots_s.clamp(0.04, 0.98)
            tr = taur_s.exp().clamp(0.006, 0.20)
            alp_v = alp_s.exp().clamp(0.014, 0.90)
            ggx_pk = 1.0 / (alp_v * alp_v * (4.0 * alp_v + 2.0))
            cs_cap = (1.25 * y_max_s / ggx_pk.clamp_min(1.0)).clamp_max(1.0)[:, None]
            cs_v = torch.minimum(cs_s.exp().clamp_max(1.0), cs_cap)
            cg_v = cg_s.exp().clamp_max(1.0)
            kap_v = kap_s.exp().clamp(1.0, 80.0)

            pred_s = eval_matfree_brdf(om_s, v_s, ns, wl, wr, tr, cs_v, alp_v, cg_v, ug, kap_v, knots=kn)
            dloss = (torch.log1p(pred_s / tau_log) - ylog_s).square().mean()
            reg2 = (
                2e-4 * wr.mean()
                + 5e-4 * cg_v.mean()
                + 2e-4 * (cs_v.square().mean(-1) / (alp_v + 0.05)).mean()
                + 1e-3 * (1.0 - (ns * n_s0).sum(-1).clamp(-1.0, 1.0)).mean()
            )
            (dloss + reg2).backward()
            opt2.step()
            sched2.step()

        with torch.no_grad():
            ns = unit(np_s)
            ug = unit(ug_s)
            wl = wlin_s.exp().clamp_max(1.2)
            wr = wramp_s.exp().clamp_max(1.2)
            wr = torch.where(wr < 3e-3, torch.zeros_like(wr), wr)
            kn = knots_s.clamp(0.04, 0.98)
            tr = taur_s.exp().clamp(0.006, 0.20)
            alp_v = alp_s.exp().clamp(0.014, 0.90)
            ggx_pk = 1.0 / (alp_v * alp_v * (4.0 * alp_v + 2.0))
            cs_cap = (1.25 * y_max_s / ggx_pk.clamp_min(1.0)).clamp_max(1.0)[:, None]
            cs_v = torch.minimum(cs_s.exp().clamp_max(1.0), cs_cap)
            cs_v = torch.where(cs_v < 2e-3, torch.zeros_like(cs_v), cs_v)
            cg_v = cg_s.exp().clamp_max(1.0)
            cg_v = torch.where(cg_v < 5e-3, torch.zeros_like(cg_v), cg_v)
            kap_v = kap_s.exp().clamp(1.0, 80.0)

            pred_s = eval_matfree_brdf(om_s, v_s, ns, wl, wr, tr, cs_v, alp_v, cg_v, ug, kap_v, knots=kn)
            err2 = (torch.log1p(pred_s / tau_log) - ylog_s).square().mean(dim=(1, 2))
            imp = err2 < err1[non_pbr] * 0.85
            acc_idx = non_pbr[imp]
            if len(acc_idx) > 0:
                g_idx = s0 + acc_idx
                ns_out[g_idx] = ns[imp]
                wlin_out[g_idx] = wl[imp]
                wramp_out[g_idx] = wr[imp]
                knots_out[g_idx] = kn[imp]
                taur_out[g_idx] = tr[imp]
                cs_out[g_idx] = cs_v[imp]
                alp_out[g_idx] = alp_v[imp]
                cg_out[g_idx] = cg_v[imp]
                ug_out[g_idx] = ug[imp]
                kap_out[g_idx] = kap_v[imp]

    return dict(ns=ns_out, w_lin=wlin_out, w_ramp=wramp_out, knots=knots_out, tau_r=taur_out,
                cs=cs_out, alp=alp_out, cg=cg_out, ug=ug_out, kap=kap_out)


class SmoothVisibility:
    """Bidirectional smooth visibility (angular Gaussian + radial sigmoid) over Embree depth cubemaps."""
    def __init__(self, cubes, nearest=16):
        n, _, w, _ = cubes.shape
        dirs = cube_directions(w).astype(np.float32)
        self.w = int(w)
        self.depth = cubes.reshape(n, -1).contiguous()
        self.dirs = torch.as_tensor(dirs, dtype=torch.float32)
        _, idx = cKDTree(dirs).query(dirs, k=min(nearest, len(dirs)))
        self.indices = torch.as_tensor(idx, dtype=torch.long)
        self.solid = self.dirs.abs().amax(dim=-1).pow(3)

    def subset(self, idx):
        sv = SmoothVisibility.__new__(SmoothVisibility)
        sv.w = self.w
        sv.depth = self.depth[idx]
        sv.dirs = self.dirs
        sv.indices = self.indices
        sv.solid = self.solid
        return sv

    def __call__(self, u, distance, sigma_deg=3.0, tau_r=0.04):
        major = u.abs().argmax(dim=-1, keepdim=True)
        ax = u.gather(-1, major)
        face = 2 * major + (ax < 0).long()

        def coord(i):
            v = u.gather(-1, (major + i) % 3) / ax.abs().clamp_min(1e-12)
            return ((v + 1.0) * 0.5 * self.w).long().clamp(0, self.w - 1)

        cell = ((face * self.w + coord(2)) * self.w + coord(1)).squeeze(-1)
        idx = self.indices[cell]
        dots = (self.dirs[idx] * u.unsqueeze(-2)).sum(-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sig2 = math.radians(sigma_deg) ** 2
        g = torch.exp((dots - 1.0) / sig2) * self.solid[idx]
        z = self.depth.gather(1, idx.flatten(1)).reshape_as(g)
        z_fin = torch.where(z.isinf(), torch.full_like(z, 1e4), z)
        hit = torch.sigmoid((z_fin - distance[..., None]) / tau_r)
        return (g * hit).sum(-1) / g.sum(-1).clamp_min(1e-20)


class MultiViewMatFreeProxy:
    """3-view Material-Free zero-ringing proxy with bidirectional smooth visibility."""
    def __init__(self, scene_name=None, mat_code=None, cache_dir=None, data_dict=None):
        if data_dict is not None:
            for k, v in data_dict.items():
                setattr(self, k, v)
            self.vis = SmoothVisibility(self.cube, nearest=16)
            return

        cache_path = Path(cache_dir) / f'matfree-{scene_name}-{mat_code}.pt' if cache_dir else None
        if cache_path and cache_path.exists():
            d = torch.load(cache_path, map_location='cpu', weights_only=False)
            for k, v in d.items():
                setattr(self, k, v)
            self.vis = SmoothVisibility(self.cube, nearest=16)
            return

        xs, wos, darks, cubes, ids_list, params_list = [], [], [], [], [], []
        for v in VIEWS:
            g = np.load(W39 / f'V/geometry/{scene_name}-{v}/surface.npz')
            ids = g['ids'].astype(np.int64)
            ids_list.append(ids)
            pts = g['x'][ids]
            x = torch.as_tensor(pts, dtype=torch.float32)
            ng = unit(torch.as_tensor(g['normal'][ids], dtype=torch.float32))
            wo = unit(torch.as_tensor(g['eye'], dtype=torch.float32)[None, :] - x)
            cube = torch.as_tensor(g['cubes'], dtype=torch.float32)

            w_dir, loc, rad, dist = basis(pts, 256)
            bpath = W40 / f'online/acquire-{mat_code}/{scene_name}-{v}/basis.f32'
            basis_rgb = torch.as_tensor(np.fromfile(bpath, '<f4').reshape(513, 10000, 3).copy(), dtype=torch.float32)
            dark = basis_rgb[0]
            d_loc = torch.as_tensor(loc, dtype=torch.float32)[None, :, :] - x[:, None, :]
            a_loc = attenuation(d_loc.square().sum(-1), rad, 1.0, urp=True)
            om_loc = unit(d_loc)
            val_loc = ((basis_rgb[257:].transpose(0, 1) - dark[:, None, :]) / (a_loc[..., None] * (dist * dist))).clamp_min(0.0)
            om_dir = torch.as_tensor(w_dir, dtype=torch.float32)[None].expand(10000, -1, -1)
            val_dir = (basis_rgb[1:257].transpose(0, 1) - dark[:, None, :]).clamp_min(0.0)

            pdict = fit_per_pixel_matfree(torch.cat([om_loc, om_dir], 1), torch.cat([val_loc, val_dir], 1), ng, wo, refine_steps=35)
            xs.append(x)
            wos.append(wo)
            darks.append(dark)
            cubes.append(cube)
            params_list.append(pdict)

        self.x = torch.cat(xs, dim=0)
        self.wo = torch.cat(wos, dim=0)
        self.dark = torch.cat(darks, dim=0)
        self.cube = torch.cat(cubes, dim=0)
        self.ids_list = ids_list
        for k in params_list[0].keys():
            setattr(self, k, torch.cat([p[k] for p in params_list], dim=0))
        self.vis = SmoothVisibility(self.cube, nearest=16)

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_d = dict(x=self.x, wo=self.wo, dark=self.dark, cube=self.cube, ids_list=self.ids_list)
            for k in params_list[0].keys():
                save_d[k] = getattr(self, k)
            torch.save(save_d, cache_path)

    def subset(self, stride=4):
        idx = torch.arange(0, len(self.x), stride)
        d = dict(
            x=self.x[idx], wo=self.wo[idx], dark=self.dark[idx], cube=self.cube[idx],
            ns=self.ns[idx], w_lin=self.w_lin[idx], w_ramp=self.w_ramp[idx], knots=self.knots[idx],
            tau_r=self.tau_r[idx], cs=self.cs[idx], alp=self.alp[idx],
            cg=self.cg[idx], ug=self.ug[idx], kap=self.kap[idx],
            ids_list=self.ids_list,
        )
        return MultiViewMatFreeProxy(data_dict=d)

    def nyquist_gates(self, alpha_nyq=0.20, kappa_nyq=20.0):
        """Per-pixel Nyquist continuation gates for sharp specular & SG lobes."""
        beta_spec = (self.alp / alpha_nyq).clamp(0.0, 1.0).square() if alpha_nyq > 0 else torch.ones_like(self.alp)
        beta_sg = (1.0 / (1.0 + (self.kap / kappa_nyq).square())).clamp(0.0, 1.0) if kappa_nyq > 0 else torch.ones_like(self.kap)
        has_sharp_spec = (self.cs.mean(-1) > 0.02).float()
        has_sharp_sg = (self.cg.mean(-1) > 0.02).float()
        active_frac = 1.0 - torch.maximum(has_sharp_spec * (1.0 - beta_spec), has_sharp_sg * (1.0 - beta_sg))
        return beta_spec, beta_sg, active_frac

    def lamp_contributions(self, pos, power, sigma_deg=3.0, tau_r=0.035,
                           beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
        delta = pos[None, :, :] - self.x[:, None, :]
        d2 = delta.square().sum(-1)
        d = d2.clamp_min(1e-10).sqrt()
        om = delta / d[..., None]
        att = attenuation(d2, 9.0, 1.0, urp=True)
        v_sh = self.vis(om, d, sigma_deg=sigma_deg, tau_r=tau_r)
        brdf = eval_matfree_brdf(
            om, self.wo, self.ns, self.w_lin, self.w_ramp, self.tau_r,
            self.cs, self.alp, self.cg, self.ug, self.kap, knots=self.knots,
            beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
        )
        return (att * v_sh * power[None, :])[..., None] * brdf

    def linear(self, pos, power, sigma_deg=3.0, tau_r=0.035,
               beta_spec=None, beta_sg=None, tau_ramp_floor=0.0):
        return self.dark + self.lamp_contributions(
            pos, power, sigma_deg=sigma_deg, tau_r=tau_r,
            beta_spec=beta_spec, beta_sg=beta_sg, tau_ramp_floor=tau_ramp_floor,
        ).sum(dim=1)


def stylized_point_response_exact(om, wo, n, base_color):
    """Exact HLSL port of Assets/LightingMvp/Shaders/StylizedPointResponse.shader."""
    ndl = (n[:, None, :] * om).sum(-1).clamp(0.0, 1.0)
    ndv = (n * wo).sum(-1).clamp(0.0, 1.0)[:, None]
    ramp = 0.28 * (ndl >= 0.18).float() + 0.38 * (ndl >= 0.48).float() + 0.48 * (ndl >= 0.76).float()
    rim = ((1.0 - ndv) >= 0.45).float() * (ndl >= 0.40).float()
    rim_col = torch.tensor([0.09, 0.21, 0.39], dtype=torch.float32)[None, None, :]
    return base_color[:, None, :] * (ramp + 0.15 * ndl)[..., None] + rim[..., None] * rim_col
