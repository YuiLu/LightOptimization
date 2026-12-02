"""Deterministic design and numerical reducer tests; native acceptance is audited separately."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blackbox_e34_o import E33, plan
from blackbox_e34_o_report import best_at, conditional, frozen_mask, residual_gates, spectrum


class E34Test(unittest.TestCase):
    def test_registered_pairs_and_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest=plan(E33(Path(folder)))
        arms=manifest["arms"]
        s=[a for a in arms if a["stage"]=="S2"]
        u=[a for a in arms if a["stage"]=="U1"]
        self.assertEqual((len(s),len(u)),(16,12))
        self.assertEqual(sum(a["id"] not in manifest["history"] for a in s),12)
        self.assertEqual(sum(a["id"] not in manifest["history"] for a in u),6)
        self.assertTrue(all(a["e31Seconds"]==300 for a in s+u))
        cases=manifest["cases"]
        for a in s:
            peers=[b for b in s if b["id"].rsplit("-",1)[0]==a["id"].rsplit("-",1)[0]]
            self.assertEqual(len({cases[b["case"]]["initial_sha256"] for b in peers}),1)
            self.assertEqual(len({cases[b["case"]]["e34ExpectedTarget"] for b in peers}),1)
        self.assertEqual(len([a for a in arms if a["stage"]=="S1"]),3)
        self.assertEqual(len([a for a in arms if a["stage"]=="C1"]),3)

    def test_conditional_isolates_independent_column_in_rank_deficient_case(self):
        p = np.array([[1,1,0],[0,0,1],[0,0,0],[0,0,0]], float)
        d = np.array([[3,4],[5,6],[0,9],[0,4]], float)
        conditioned, rank = conditional(p,d,1e-6)
        self.assertEqual(rank,2)
        np.testing.assert_allclose(conditioned, np.vstack((np.zeros((2,2)),d[2:])),atol=1e-14)
        np.testing.assert_allclose(p.T@conditioned, 0,atol=1e-14)
        self.assertEqual(spectrum(p,1e-6)[1:], (2,None))

    def test_frozen_angle_and_unopened_position_are_literal(self):
        layout=[{"encoding_index":"1"}, {"encoding_index":"-1","coordinate":"SpotTangentU","lamp":"1"},
                {"encoding_index":"-1","coordinate":"SpotTangentV","lamp":"1"}]
        c={"e28Spots":[0]}
        self.assertEqual(frozen_mask(layout,c,[False,True,True],[0.]*11),[0,1,2,3,4,5,9,10])

    def test_budget_selects_real_incumbent_only(self):
        rows=[dict(images=3,f=4),dict(images=6,f=3),dict(images=9,f=1)]
        self.assertIsNone(best_at(rows,"images",2))
        self.assertEqual(best_at(rows,"images",8)["f"],3)

    def test_low_rank_gate_never_uses_historical_positive_as_second_failure(self):
        _,g=residual_gates([],[],dict())
        self.assertEqual(g["status"],"not_triggered")
        self.assertEqual(g["required_distinct_failure_states"],2)


if __name__=="__main__":
    unittest.main()
