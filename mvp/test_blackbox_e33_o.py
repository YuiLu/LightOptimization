import unittest
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from blackbox_e33_o import near, rotated
from blackbox_e33_o_report import inv_log, put, signed_log, scale_table, target_repeat


class E33Numerics(unittest.TestCase):
    def test_spherical_start_uses_axial_angle_and_unit_length(self):
        for d in ([0, -1, 0], [1, 0, 0], [1, 2, 3]):
            q=np.asarray(d)/np.linalg.norm(d)
            for degrees in (.1, 5, 20):
                p=rotated(d,degrees,math.pi/6)
                self.assertAlmostEqual(np.linalg.norm(p),1)
                self.assertAlmostEqual(math.degrees(math.atan2(np.linalg.norm(np.cross(p,q)),np.dot(p,q))),degrees)

    def test_near_start_freezes_chroma_intensity_and_cone(self):
        gt=[.5,.5,.5,.3,.6,.4,0,0,1,.5,.25]
        jitter=[.51,.5,.5,.2,.7,.2,*rotated([0,0,1],5,math.pi/6),.5,.25]
        a=near(dict(truth=gt,initial=jitter,e28Spots=[0],active=[0]),2,2)["initial"]
        self.assertAlmostEqual(a[0],.502)
        self.assertEqual(a[3:6],gt[3:6]);self.assertEqual(a[-2:],gt[-2:])
        self.assertAlmostEqual(math.degrees(math.acos(a[-3])),2)

    def test_signed_mapping_safely_inverts_negative_values(self):
        r=np.array([-1.,-.01,-1e-11,0,1e-12,.05,10])
        np.testing.assert_allclose(inv_log(signed_log(r,.13),.13), r, rtol=2e-14)

    def test_scale_gate_needs_both_radii_and_two_fixture_families(self):
        fixtures=("mid","complex-L2")
        policy={"spot_validation":{"rule_order":["alpha:0.1"]},"S5":{"selection_order":[]}}
        meta=[]; signal=[]
        for name in fixtures:
            for tilt in (5,20):
                k=f"S12-{name}-{tilt:02d}-Hard-L2";meta.append(dict(arm=k,outer_deg=50,inner_deg=30))
                signal.extend([dict(arm=k,sector=0,h=1,predictable=True,e2=1.,e5=1.,s2=True,s5=True),
                               dict(arm=k,sector=0,h=2.5,predictable=True,e2=.6,e5=.75,s2=True,s5=True)])
        _,hits,_,_=scale_table(signal,meta,policy)
        self.assertEqual(hits,["alpha:0.1"])
        _,hits,_,_=scale_table(signal[:-1],meta,policy)
        self.assertEqual(hits,[])

    def test_gt_gate_rejects_wrong_target_even_when_repeat_is_stable(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp); a=dict(id="S3-single",e32SingleView=True)
            row=dict(view=0,frozen_hash="room",first_hash="matte",second_hash="matte",first_raw=1.,repeat_raw=0.)
            put(p/"e32-target-repeat.csv",[row])
            with self.assertRaisesRegex(ValueError,"Frozen GT mismatch"):
                target_repeat(a,p)
            row.update(frozen_hash="matte",first_raw=0.)
            put(p/"e32-target-repeat.csv",[row])
            self.assertEqual(target_repeat(a,p)[1:],(True,0.,0.))


if __name__=="__main__":unittest.main()
