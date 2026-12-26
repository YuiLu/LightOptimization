"""Unit & Archive Integrity Tests for E43-O and E44-O (no Unity launch required)."""
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT_MVP = Path(__file__).resolve().parent
ROOT = ROOT_MVP.parent
if str(ROOT_MVP) not in sys.path:
    sys.path.insert(0, str(ROOT_MVP))

from e42_proxy import eval_matfree_brdf, unit
from e43_solver import urp_attenuation_var_range
from e44_mixed_solver import (
    ICO_DIRS, MixedRig, build_mixed_dictionary, linear_mixed, mdl_mixed,
    proxy_jacobian_mixed, solve_mixed_group_sparse_bb, spot_cone_atten, tangent_basis_s2,
)


class _DummyProxy:
    """Minimal synthetic Material-Free proxy for fast offline mathematical checks."""
    def __init__(self, n=128):
        g = torch.Generator().manual_seed(44)
        self.x = torch.rand((n, 3), generator=g) * 4.0
        self.ns = unit(torch.randn((n, 3), generator=g))
        self.wo = unit(torch.tensor([2.0, 3.0, 2.0])[None] - self.x)
        self.dark = torch.full((n, 3), 0.01)
        self.w_lin = torch.rand((n, 3), generator=g) * 0.4 + 0.1
        self.w_ramp = torch.zeros((n, 8, 3))
        self.tau_r = torch.full((n,), 0.05)
        self.cs = torch.rand((n, 3), generator=g) * 0.05
        self.alp = torch.full((n,), 0.35)
        self.cg = torch.zeros((n, 3))
        self.ug = self.ns.clone()
        self.kap = torch.full((n,), 8.0)
        self.knots = torch.linspace(0.1, 0.9, 8)[None].repeat(n, 1)

    def vis(self, om, dist, sigma_deg=3.0, tau_r=0.035):
        return torch.ones(om.shape[:2], dtype=om.dtype)


class TestE43E44(unittest.TestCase):
    def test_urp_attenuation_and_spot_cone_exact(self):
        d2 = torch.tensor([[1.0, 4.0, 25.0]])
        rng = torch.tensor([[5.0, 5.0, 5.0]])
        att = urp_attenuation_var_range(d2, rng)
        # At d == range (d2 == r2 == 25), URP smooth cutoff must vanish identically
        self.assertAlmostEqual(float(att[0, 2]), 0.0, places=7)
        self.assertGreater(float(att[0, 0]), float(att[0, 1]))

        # Spot cone: om points surface -> light, so on-axis surface has om == -spot_dir
        om = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]])  # (1, 3, 3)
        is_sp = torch.tensor([True, True, False])
        sdir = torch.tensor([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
        outer = torch.tensor([60.0, 60.0, 60.0])
        ir = torch.tensor([0.5, 0.5, 0.5])
        cone = spot_cone_atten(om, is_sp, sdir, outer, ir, skirt_deg=0.0)
        self.assertAlmostEqual(float(cone[0, 0]), 1.0, places=6)  # on-axis Spot == 1
        self.assertAlmostEqual(float(cone[0, 1]), 0.0, places=6)  # 90 deg off-axis (outside 30 deg half-angle) == 0
        self.assertAlmostEqual(float(cone[0, 2]), 1.0, places=6)  # Point light always == 1

    def test_mixed_jacobian_matches_finite_differences(self):
        proxy = _DummyProxy(n=160)
        g_amb = torch.rand((160, 3), generator=torch.Generator().manual_seed(7)) * 0.3 + 0.05
        rig = MixedRig(
            pos=torch.tensor([[1.2, 2.5, 1.8], [2.8, 2.7, 2.4]]),
            rgb=torch.tensor([[1.8, 1.2, 0.7], [2.5, 1.1, 2.1]]),
            rng=torch.tensor([6.0, 7.2]),
            is_spot=torch.tensor([False, True]),
            spot_dir=torch.tensor([[0.0, -1.0, 0.0], [-0.35, -0.88, -0.32]]),
            outer_deg=torch.tensor([60.0, 72.0]),
            inner_ratio=torch.tensor([0.5, 0.45]),
            amb_rgb=torch.tensor([0.06, 0.08, 0.12]),
        )
        tau = 0.06
        lin0 = linear_mixed(proxy, proxy.dark, g_amb, rig.amb_rgb, rig.pos, rig.rgb, rig.rng,
                            rig.is_spot, rig.spot_dir, rig.outer_deg, rig.inner_ratio)
        j_mat, offsets, tangents, amb_off = proxy_jacobian_mixed(proxy, g_amb, rig, lin0, fit_global=True, tau=tau, eps_ang=1e-3)
        # 7 (Point) + 11 (Spot) + 3 (Global Ambient) = 21 columns
        self.assertEqual(j_mat.shape, (160 * 3, 21))
        self.assertEqual(offsets, [(0, 7), (7, 11)])
        self.assertEqual(amb_off, 18)

        # Verify analytical log_R, S^2 tangent dir, and analytical Global Ambient columns against numerical log1p FD
        def f_log(r_o):
            pred = linear_mixed(proxy, proxy.dark, g_amb, r_o.amb_rgb, r_o.pos, r_o.rgb, r_o.rng,
                                r_o.is_spot, r_o.spot_dir, r_o.outer_deg, r_o.inner_ratio)
            return torch.log1p(pred.clamp_min(0.0) / tau).reshape(-1)

        eps = 1e-3
        # Check Point log_R (col 3)
        rp, rm = rig.clone(), rig.clone()
        rp.rgb[0, 0] *= math.exp(eps); rm.rgb[0, 0] *= math.exp(-eps)
        fd = (f_log(rp) - f_log(rm)) / (2 * eps)
        cos_sim = float(torch.dot(j_mat[:, 3], fd) / (j_mat[:, 3].norm() * fd.norm()))
        self.assertGreater(cos_sim, 0.9999)

        # Check Spot S^2 tangent direction col (7 + 7 = 14)
        t1, _ = tangents[1]
        rp, rm = rig.clone(), rig.clone()
        rp.spot_dir[1] = unit(rig.spot_dir[1] + eps * torch.from_numpy(t1))
        rm.spot_dir[1] = unit(rig.spot_dir[1] - eps * torch.from_numpy(t1))
        fd_d = (f_log(rp) - f_log(rm)) / (2 * eps)
        cos_d = float(torch.dot(j_mat[:, 14], fd_d) / (j_mat[:, 14].norm() * fd_d.norm()))
        self.assertGreater(cos_d, 0.999)

        # Check Global Ambient R col (18)
        rp, rm = rig.clone(), rig.clone()
        rp.amb_rgb[0] += eps; rm.amb_rgb[0] -= eps
        fd_a = (f_log(rp) - f_log(rm)) / (2 * eps)
        cos_a = float(torch.dot(j_mat[:, 18], fd_a) / (j_mat[:, 18].norm() * fd_a.norm()))
        self.assertGreater(cos_a, 0.9999)

    def test_mixed_dictionary_and_convex_bb(self):
        proxy = _DummyProxy(n=96)
        pool = np.random.default_rng(1).uniform([0.5, 1.0, 0.5], [3.5, 3.0, 3.5], size=(16, 3)).astype(np.float32)
        dpack = build_mixed_dictionary(proxy, pool, n_spot_anchors=6)
        self.assertEqual(len(dpack['c_all']), 16 + 6 * len(ICO_DIRS))
        c_dict = dpack['c_all']
        w_true = torch.zeros((len(c_dict), 3))
        w_true[2] = torch.tensor([1.5, 0.8, 0.4])
        pred_true = proxy.dark + (w_true[:, None, :] * c_dict).sum(dim=0)
        log_tgt = torch.log1p(pred_true / 0.10)
        unsat = torch.ones_like(log_tgt, dtype=torch.bool)
        w0 = torch.full_like(w_true, 0.01)
        lam = torch.full((len(c_dict),), 1e-5)
        w_opt, f_opt = solve_mixed_group_sparse_bb(c_dict, proxy.dark, log_tgt, unsat, lam, w0, iters=50, tau=0.10)
        self.assertTrue(torch.isfinite(w_opt).all())
        self.assertLess(f_opt, 1e-3)

    def test_archives_hashes_and_key_metrics(self):
        for arc in ('blackbox-e43-o', 'blackbox-e44-o'):
            d = ROOT / 'docs' / arc
            manifest = (d / 'hashes.txt').read_text(encoding='utf-8').strip().splitlines()
            self.assertGreaterEqual(len(manifest), 6)
            for line in manifest:
                expected_h, rel = line.split('  ', 1)
                actual_h = hashlib.sha256((d / rel).read_bytes()).hexdigest()
                self.assertEqual(actual_h, expected_h, f'Hash mismatch for {arc}/{rel}')

        # Spot-check key headline archived numbers match JSON solutions
        r43 = json.loads((ROOT / 'docs/blackbox-e43-o/solutions-e43.json').read_text(encoding='utf-8'))
        self.assertEqual(r43['alchemist-real-rgb-k6']['k_est'], 6)
        self.assertEqual(r43['alchemist-mar7th-k10']['k_est'], 10)
        self.assertEqual(r43['alchemist-stylized-k8']['k_est'], 8)
        self.assertEqual(sum(v['n_5cm'] for v in r43.values()), 23)

        r44m = json.loads((ROOT / 'docs/blackbox-e44-o/mar7th-solutions.json').read_text(encoding='utf-8'))
        self.assertEqual(r44m['mar7th-mixed-gt-k8']['type_acc'], '8/8')
        self.assertGreater(r44m['mar7th-mixed-gt-k8']['PSNR_V3'], 65.0)
        self.assertGreater(r44m['mar7th-authored-real']['PSNR_V3'], 28.0)

    def test_module_imports_clean(self):
        import e43_host
        import e43_solver
        import e44_mixed_host
        import e44_mixed_solver
        import e44_mar7th_host
        import e44_mar7th_solver
        self.assertTrue(hasattr(e43_host, 'e43_overlay'))
        self.assertTrue(hasattr(e44_mixed_host, 'e44_overlay'))
        self.assertTrue(hasattr(e44_mar7th_host, 'staged_mar7th_bridge'))
        self.assertTrue(hasattr(e44_mar7th_solver, 'Mar7thMatFreeProxy'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
