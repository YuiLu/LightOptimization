"""Fast, renderer-independent checks of the E32-O protocol and offline gates."""
import unittest

from blackbox_e32_o import factor
from blackbox_e32_o_report import candidate_gain, matching, wilson


class E32ProtocolTests(unittest.TestCase):
    def test_factor_copies_only_designated_components(self):
        c={"active":[0],"e28Colors":["colored"],"e28Spots":[0],"truth":[0.0]*11,"initial":[1.0]*11}
        expect={"A0":range(11),"A1":range(3),"A2":range(6,9),"A3":[3],"A4":[4,5],
                "A5":[0,1,2,6,7,8],"A6":[0,1,2,6,7,8]}
        for arm,indices in expect.items():
            self.assertEqual([i for i,v in enumerate(factor(c,arm)) if v],list(indices))

    def test_one_to_one_is_not_nearest_distance(self):
        c={"active":[0,1],"e28Colors":["original","original"],"e28Spots":[],"truth":[0,0,0,.5,.10,0,0,.5]}
        d={"lamps":2,"boundsMin":dict(x=0,y=0,z=0),"boundsMax":dict(x=1,y=1,z=1)}
        # The middle candidate covers both GT lights; the other is too far away.
        m=matching(c,[.05,0,0,.5,.8,0,0,.5],d)
        self.assertAlmostEqual(m["max_nearest_same_type_cm"],5.)
        self.assertEqual(m["joint_5cm_2deg"],1)
        self.assertGreater(m["hungarian_max_cm"],50.)

    def test_two_scales_and_equal_cost(self):
        def row(g,n,h,a,b,legal="1"):
            return dict(group=g,direction=n,scale=str(h),symmetric=legal,plus_legal=legal,minus_legal=legal,
                        f0_half="1",noise="1e-9",f_plus_half=str(a),f_minus_half=str(b))
        m=[row("model","w",.25,.8,1.1),row("model","w",.5,.7,1.1),row("model","w",1,.5,1)]
        d=[row("direct","x",.25,.85,1.1),row("direct","x",.5,.83,1.2)]
        r=candidate_gain(m+d)
        self.assertEqual(r["matched_evaluations_per_group"],4)
        self.assertEqual(r["best_model_half_f"],.7)
        self.assertEqual(r["qualifying_directions"],["w"])
        self.assertEqual(candidate_gain([m[0]]+d)["qualifying_directions"],[])
        self.assertEqual(candidate_gain(m+[row("direct","x",.25,.4,1.1)])["qualifying_directions"],[])

    def test_wilson_small_samples(self):
        lo,hi=wilson(2,2)
        self.assertLess(lo,.8)
        self.assertEqual(hi,1.)
        self.assertEqual(wilson(0,0),(None,None))


if __name__=="__main__":
    unittest.main()
