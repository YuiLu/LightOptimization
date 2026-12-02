"""Contract tests for the E32-C to E32-O replay, without Unity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from blackbox_e32_od import compare_scene, rig_separation, select


def rig(a, b):
    return [dict(p=dict(x=x,y=0,z=0),intensity=i+1) for i,x in enumerate((a,b))]


class CandidateHandoffTests(unittest.TestCase):
    def test_bottleneck_ignores_slot_order_and_strength(self):
        self.assertAlmostEqual(rig_separation(rig(0,2), rig(2.05,.03)), 5)
        self.assertAlmostEqual(rig_separation(rig(0,1), rig(.1,.01)), 90)
        with self.assertRaises(ValueError):
            rig_separation(rig(0,1), [])

    def selection_fixture(self):
        starts, score = [], {}
        for i in range(8):
            for m in range(2):
                ident = f"{i}-C{m+1}"
                initial = .1 + .01*i + .001*m
                final = .01 + .001*i
                stop = "no_decreasing_step"
                if i == 0:
                    final, stop = 1e-11+m*1e-12, "near_zero_residual"
                if i == 4 and m == 1:
                    final = 3e-5
                starts.append(dict(id=ident, group="ranked_candidate", case_id=f"case-{i//2}", pool_seed=i%2,
                                   candidate_method=f"C{m+1}", initial_train_F=initial,
                                   rig_native_parameters=rig(i+(2 if i==6 else .01)*m,i+3)))
                score[ident] = dict(initial_F=initial, final_F=final, stop=stop)
        return starts, score

    def test_selection_is_invariant_to_order_and_offline_fields(self):
        starts, score = self.selection_fixture()
        expect = select(starts,score)
        self.assertEqual([r["id"] for r in expect], ["0-C1","7-C1","4-C2","6-C2"])
        polluted = list(reversed(copy.deepcopy(starts)))
        for i, r in enumerate(polluted):
            r.update(final_pass=bool(i%2), final_held_log=42*i, final_gt_error=i)
        self.assertEqual(select(polluted, score), expect)
        with self.assertRaises(ValueError):
            select(starts[:-1],score)

    def test_render_receipt_allows_device_but_not_pose_or_settings_change(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"scene.json"
            reference = dict(gpu="other card", driver="other version", pipeline_hash="abc",
                             camera_ids=[dict(id=0, view=[1.,0.,0.])])
            local = dict(reference, gpu="local gpu")
            path.write_text(json.dumps(local), encoding="utf8")
            self.assertEqual(compare_scene(path, reference),local)
            local["camera_ids"] = [dict(id=0, view=[.9,0.,0.])]
            path.write_text(json.dumps(local), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "camera_ids"):
                compare_scene(path, reference)


if __name__ == "__main__":
    unittest.main()
