"""Tests for the E37-O offline matching and numerical input gate."""
import itertools
import unittest

import numpy as np

from blackbox_e37_o_preflight import CHANNELS, compare
from blackbox_e37_o_support import joint_count, match_bottleneck, pose_hash


def lamp(x, p):
    return {'p': {'x': x, 'y': 0., 'z': 0.}, 'intensity': p}


class MatchingTests(unittest.TestCase):
    def test_bottleneck_before_total_distance(self):
        ids, d = match_bottleneck([[0., 4.], [4., 6.]])
        self.assertEqual(ids, [1, 0])
        self.assertEqual(max(d), 4.)

    def test_total_before_stable_id(self):
        ids, _ = match_bottleneck([[1., 1.], [0., 1.]])
        self.assertEqual(ids, [1, 0])
        for n in (2, 6):
            ids, _ = match_bottleneck(np.zeros((2, n)))
            self.assertEqual(ids, [0, 1])

    def test_against_small_exhaustive_oracle(self):
        rng = np.random.default_rng(37)
        for k, n in ((1, 4), (3, 5), (4, 4)):
            for _ in range(12):
                d = rng.integers(0, 10, size=(k, n))
                ids, _ = match_bottleneck(d)
                pairs = [(max(d[i, j] for i,j in enumerate(x)), sum(d[i,j] for i,j in enumerate(x)), x)
                         for x in itertools.permutations(range(n), k)]
                self.assertEqual(tuple(ids), min(pairs)[-1])

    def test_joint_is_not_position_or_intensity_alone(self):
        gt = [lamp(0, 1.), lamp(.1, 2.)]
        self.assertEqual(joint_count(gt, [lamp(0, 2.), lamp(.1, 1.)]), 0)
        self.assertEqual(joint_count(gt, [lamp(.04, 2.), lamp(.04, 1.)]), 1)
        self.assertEqual(joint_count(gt, list(reversed(gt))), 2)
        self.assertEqual(joint_count(gt, [gt[0], gt[0]]), 1)

    def test_f32_and_slot_order(self):
        self.assertEqual(pose_hash([lamp(1., 2.)]), pose_hash([lamp(1.+1e-9, 2.)]))
        self.assertNotEqual(pose_hash([lamp(1., 1.), lamp(1., 2.)]), pose_hash([lamp(1., 2.), lamp(1., 1.)]))


class NativeGateTests(unittest.TestCase):
    def test_bitwise_and_numeric_are_distinct(self):
        a = np.ones(CHANNELS, dtype='<f4').tobytes()
        b = np.full(CHANNELS, 1.0000001, dtype='<f4').tobytes()
        self.assertTrue(compare(a, a, a)['bitwise_identical'])
        check = compare(a, b, a)
        self.assertTrue(check['passed'])
        self.assertFalse(check['bitwise_identical'])
        self.assertGreater(check['raw_relative_l2'], 0.)

    def test_log_gate_even_when_raw_is_small(self):
        t = np.ones(CHANNELS, dtype='<f4').tobytes()
        a = np.full(CHANNELS, 1.5, dtype='<f4').tobytes()
        b = np.full(CHANNELS, 1.500001, dtype='<f4').tobytes()
        check = compare(a, b, t)
        self.assertLess(check['raw_relative_l2'], 1e-5)
        self.assertGreater(check['log_F_delta'], 1e-10)
        self.assertFalse(check['passed'])

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            compare(b'', b'', b'')


if __name__ == '__main__':
    unittest.main()
