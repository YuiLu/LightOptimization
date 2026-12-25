"""Fast synthetic unit tests for E41-O logic. No Unity, GPU, or image cache required."""
from __future__ import annotations

import unittest
import numpy as np

from e41_base import display_curve, is_severe, raw_l2, state_key, f32_to_rig, rig_to_f32
from e41_p1 import align_pair_on_axis
from e41_p2 import project_roi_to_train


def mk_acc(points):
    """Helper to build synthetic accepted-step rows [(k, cam_net, billed_s, worst_raw, worst_view), ...]."""
    out = []
    for k, cam, sec, w, v in points:
        out.append(dict(
            k=k, role='S0' if k == 0 else 'step', cameras_net=cam, billed_s=sec,
            state=f'st-{k}-{cam}', V3_raw=w if v == 3 else w * 0.5, V4_raw=w if v == 4 else w * 0.5,
            worst_raw=w, worst_view=v,
        ))
    out[-1]['role'] = 'L'
    return out


class TestE41CoreLogic(unittest.TestCase):
    def test_severe_dual_threshold(self):
        # Must exceed BOTH 1.25x and +0.005
        self.assertFalse(is_severe(0.001, 0.005))   # 5x but delta 0.004 <= 0.005
        self.assertTrue(is_severe(0.001, 0.0061))   # >1.25x and delta > 0.005
        self.assertFalse(is_severe(1.0, 1.25))      # exact boundary 1.25x -> False
        self.assertTrue(is_severe(1.0, 1.2501))

    def test_dedup_key_preserves_order_and_float32(self):
        a = np.arange(28, dtype='<f4').reshape(7, 4)
        b = a.copy()
        b[[0, 1]] = b[[1, 0]]
        self.assertNotEqual(state_key('k', 'A', a), state_key('k', 'A', b))
        self.assertTrue(np.array_equal(a, rig_to_f32(f32_to_rig(a))))

    def test_display_curve_bounds_and_monotone(self):
        xs = np.array([-1.0, 0.0, 0.001, 0.01, 1.0, 10.0, 300.0])
        ys = display_curve(xs)
        self.assertEqual(ys[0], 0.0)
        self.assertEqual(ys[1], 0.0)
        self.assertTrue(np.all(np.diff(ys[1:]) >= 0))
        self.assertAlmostEqual(ys[-1], 1.0, places=6)

    def test_dual_axis_carry_forward_and_waiting_for_s0(self):
        # Ref starts at 40s, Test starts at 50s; Ref improves during 40..50s before Test has S0
        ref = mk_acc([(0, 0, 40.0, 1.0, 3), (1, 100, 45.0, 0.5, 3), (2, 200, 55.0, 0.2, 3)])
        test = mk_acc([(0, 0, 50.0, 0.8, 3), (1, 150, 60.0, 0.8, 3), (2, 250, 65.0, 0.8, 3)])
        comp = dict(group='P1-C3', key='k', scene='s', material='A', ref_id='r', test_id='t')

        al_c, sum_c = align_pair_on_axis(comp, ref, test, 'cameras_net', 1e-12)
        # On cameras axis: t=0: (1.0, 0.8) test_better; t=100: (0.5, 0.8) rank_flip + first_severe!
        # t=150: (0.5, 0.8) sustained severe!
        self.assertEqual(sum_c['initial_order'], 'test_better')
        self.assertEqual(sum_c['rank_flip']['ev']['axis_value'], 100)
        self.assertEqual(sum_c['rank_flip']['cause'], 'ref_better_only')
        self.assertEqual(sum_c['first_severe']['axis_value'], 100)
        self.assertEqual(sum_c['sustained_severe']['axis_value'], 100)
        # At t=100, test did NOT update (carried forward)
        ev100 = next(a for a in al_c if a['axis_value'] == 100)
        self.assertTrue(ev100['ref_updated'])
        self.assertFalse(ev100['test_updated'])
        # At t=250, ref already stopped at 200 -> test_only_after_ref_stop
        ev250 = next(a for a in al_c if a['axis_value'] == 250)
        self.assertEqual(ev250['active_regime'], 'test_only_after_ref_stop')

        # On seconds axis: t=40 and t=45 are NOT comparable (waiting for test S0 at 50s!)
        al_s, sum_s = align_pair_on_axis(comp, ref, test, 'billed_s', 1e-12)
        self.assertFalse(al_s[0]['comparable'])
        self.assertFalse(al_s[1]['comparable'])
        self.assertEqual(al_s[0]['B'], '')
        self.assertTrue(al_s[2]['comparable'])
        self.assertEqual(al_s[2]['axis_value'], 50.0)
        # At t=50s, ref is already at 0.5 while test is at 0.8 -> immediately severe!
        self.assertEqual(sum_s['first_severe']['axis_value'], 50.0)

    def test_single_spike_vs_sustained_and_recovery(self):
        ref = mk_acc([(0, 0, 10.0, 1.0, 3), (1, 50, 15.0, 1.0, 3), (2, 100, 20.0, 1.0, 3),
                      (3, 150, 25.0, 1.0, 3), (4, 200, 30.0, 1.0, 3), (5, 250, 35.0, 1.0, 3)])
        test = mk_acc([(0, 0, 10.0, 1.0, 3), (1, 50, 15.0, 1.5, 3), (2, 100, 20.0, 1.0, 3),
                       (3, 150, 25.0, 1.5, 3), (4, 200, 30.0, 1.6, 3), (5, 250, 35.0, 1.0, 3)])
        comp = dict(group='H-C', key='k', scene='s', material='C', ref_id='r', test_id='t')
        _, s = align_pair_on_axis(comp, ref, test, 'cameras_net', 1e-12)
        self.assertEqual(s['first_severe']['axis_value'], 50)
        self.assertEqual(s['sustained_severe']['axis_value'], 150)
        self.assertTrue(s['recovered_after_sustained'])
        self.assertFalse(s['L_severe'])

    def test_backprojection_visibility_occlusion_and_receiver_mismatch(self):
        # Synthetic 448x256 camera geometry where V3 and V0 share identical pose;
        # pixel 0 is visible & sampled; pixel 1 is occluded in depth; pixel 2 has wrong receiver ID.
        N = 448 * 256
        K = np.array([[200.0, 0.0, 224.0], [0.0, 200.0, 128.0], [0.0, 0.0, 1.0]])
        R = np.eye(3)
        eye = np.zeros(3)
        # Construct 3 pixels at (u=224, r=128), (225, 128), (226, 128) at z=5.0
        idxs = np.array([128 * 448 + 224, 128 * 448 + 225, 128 * 448 + 226], dtype=np.int64)
        pts = np.zeros((N, 3))
        for p in idxs:
            u, r = p % 448, p // 448
            pts[p] = [((u + 0.5) - 224.0) / 200.0 * 5.0, ((r + 0.5) - 128.0) / 200.0 * 5.0, 5.0]

        def make_cam(depth_arr, rec_arr, samp_set):
            sm = np.zeros(N, dtype=bool)
            sm[list(samp_set)] = True
            return dict(near=0.1, far=100.0, eye=eye, R=R, K=K, pts=pts, depth=depth_arr,
                        valid=depth_arr > 0, receiver_id=rec_arr, receiver_selected=np.ones(N, dtype=bool),
                        sample_mask=sm)

        d_held = np.zeros(N); d_held[idxs] = 5.0
        r_held = np.full(N, -1); r_held[idxs] = 7

        # V0: pix0 exact (d=5.0, rec=7, sampled); pix1 occluded (d=4.0); pix2 wrong rec (d=5.0, rec=9)
        d0 = d_held.copy(); d0[idxs[1]] = 4.0
        r0 = r_held.copy(); r0[idxs[2]] = 9
        # T1, T2: all out of sight (empty)
        d_empty = np.zeros(N); r_empty = np.full(N, -1)

        geom = {
            3: make_cam(d_held, r_held, set()),
            0: make_cam(d0, r0, {int(idxs[0])}),
            5: make_cam(d_empty, r_empty, set()),
            6: make_cam(d_empty, r_empty, set()),
        }
        # Weight pix0=0.5, pix1=0.3, pix2=0.2
        res = project_roi_to_train(geom, 3, idxs, np.array([0.5, 0.3, 0.2]))
        self.assertAlmostEqual(res['union_vis_1x_w'], 0.5)
        self.assertAlmostEqual(res['union_sample_hit_1x_w'], 0.5)
        self.assertAlmostEqual(res['per_view'][0]['depth_occluded_w'], 0.3)
        self.assertAlmostEqual(res['per_view'][0]['receiver_mismatch_w'], 0.2)


if __name__ == '__main__':
    unittest.main()
