"""E35 design/receipts reducers. Native parity is exercised by the R batch policy."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from blackbox_e35_o import design
from blackbox_e35_o_diagnostics import numeric
from blackbox_e35_o_report import checkpoints, decompose_gram, contrast
from blackbox_e34_o_report import conditional


class E35Test(unittest.TestCase):
    def test_design_has_distinct_rigs_and_8_exact_triplets(self):
        d=design()
        self.assertEqual(len(d['U']),24)
        self.assertEqual(len({u['id'] for u in d['U']}),24)
        self.assertEqual([len(d['gt'][k]['active']) for k in 'AB'],[2,7])
        self.assertEqual([len(d['gt'][k]['e28Spots']) for k in 'AB'],[2,3])
        self.assertEqual([len(d['gt'][k]['truth']) for k in 'AB'],[52,57])
        self.assertEqual(d['training'],[0,1,2]); self.assertEqual(d['held_out'],[5,6])
        for seed in d['seeds']:
            for fixture in 'AB':
                for dist in 'AB':
                    self.assertEqual({z['unlock'] for z in d['U'] if (z['gt'],z['seed'],z['distribution'])==(fixture,seed,dist)},{0,1,4})

    def test_full_gram_preserves_conditioned_information(self):
        j=np.array([[2.,1.,1.],[0.,4.,3.],[0.,0.,5.],[3.,5.,4.]])
        g=j.T@j; x=decompose_gram(g)
        np.testing.assert_allclose(x.T@x,g,atol=2e-13)
        p=conditional(j[:,:2],j[:,2:],1e-6)[0]
        q=conditional(x[:,:2],x[:,2:],1e-6)[0]
        self.assertAlmostEqual(np.linalg.norm(q),np.linalg.norm(p))
        with self.assertRaises(ValueError): decompose_gram(np.diag([-1.,2.]))

    def test_nonzero_low_rank_update_with_trust_scale(self):
        rng=np.random.default_rng(35)
        J=rng.normal(size=(200,8)); r=rng.normal(size=200)
        s=np.geomspace(.02,2,8)
        U=np.linalg.qr(rng.normal(size=(8,3)))[0]
        D=(J*s)@U+rng.normal(size=(200,3))*.1
        E=D-(J*s)@U; W=U/s[:,None]; Jc=J+E@W.T
        A=J.T@E
        GC=J.T@J+A@W.T+W@A.T+W@(E.T@E)@W.T
        gC=J.T@r+W@(E.T@r)
        self.assertGreater(np.linalg.norm(Jc-J),1.)
        np.testing.assert_allclose(GC,Jc.T@Jc,atol=5e-12)
        np.testing.assert_allclose(gC,Jc.T@r,atol=5e-12)
        np.testing.assert_allclose((Jc*s)@U,D,atol=5e-12)
        np.testing.assert_allclose(((Jc-J)*s)@(np.eye(8)-U@U.T),0,atol=5e-12)
        self.assertGreater(np.linalg.eigvalsh(GC)[0],0.)

    def test_checkpoints_do_not_extend_stopped_trajectories(self):
        q=[dict(completed_s=70,total_images=4725)]
        z=[dict(completed_s=50,images=3000,f=1,pass_='1',**{'pass':'1'})]
        r=checkpoints(dict(id='run'),dict(optimizationSeconds=70,stop='no_decreasing_step'),q,z)
        self.assertEqual([(x['kind'],x['checkpoint']) for x in r if x['status']=='reached'],[('s',60),('images',4725)])
        self.assertTrue(all(x['F'] is None for x in r if x['status']=='unreached'))
        self.assertTrue(np.isnan(numeric(None)))

    def test_pair_uses_actual_prefix_at_common_budget(self):
        v=[dict(arm=m,stage='U',gt='A',seed=1,distribution='B',variant=m,seconds=s,images=n,pass_=b,final_held_raw=.1)
           for m,s,n,b in [('U0',15,15,False),('U1',10,9,False),('U4',20,21,True)]]
        cost={'U0':[{"f":.75,"completed_s":8,"images":9,"pass":"0"}], 'U1':[{"f":.8,"completed_s":9,"images":9,"pass":"0"}],
              'U4':[{"f":1,"completed_s":1,"images":3,"pass":"0"},{"f":.5,"completed_s":17,"images":18,"pass":"1"}]}
        rows=contrast(v,cost)
        self.assertTrue(all(x['F_U4']==1 and x['pass_U4']=='0' and x['final_pass_U4'] for x in rows))


if __name__=='__main__':
    unittest.main()
